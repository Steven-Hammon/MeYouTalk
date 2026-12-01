"""Hybrid text-to-image timing using existing Rhubarb/PocketSphinx models.

The coarse stage matches sequences. A second stage acoustically aligns phones
in detected sentence windows, retaining explicitly labelled coarse estimates
when it misses too much voiced audio. Transcript phones determine image identity.
"""
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from spelling import pronounce

ROOT = Path(__file__).resolve().parent
DICT = ROOT/"tools/Rhubarb-Lip-Sync-1.14.0-Windows/res/sphinx/cmudict-en-us.dict"
if not DICT.is_file():                  # Rhubarb not installed (yet): the same CMU dictionary ships with pocketsphinx
    try:
        import pocketsphinx as _ps
        DICT = Path(_ps.__file__).resolve().parent/"model/en-us/cmudict-en-us.dict"
    except ImportError:
        pass
VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
GROUPS = [set("P B M".split()), set("F V".split()), set("T D S Z TH DH".split()),
          set("K G NG".split()), set("CH JH SH ZH".split()), set("N L R".split()),
          set("IY IH Y".split()), set("UW UH OW W".split()), set("AA AH AE EH AY EY AW AO OY ER".split())]
STATE = {p: "B" for p in "IY IH Y S Z T D N NG K G CH JH SH ZH TH DH".split()}
STATE.update({p:"A" for p in "P B M".split()})
STATE.update({"F":"G", "V":"G", "L":"H", "W":"F", "UW":"F", "EH":"C", "AE":"C",
              "AH":"C", "AA":"D", "AO":"E", "UH":"E", "ER":"E", "R":"E", "HH":"C"})
DIPHTHONGS = {"AY": ("D", "B"), "AW": ("D", "F"), "OW": ("E", "F"),
              "OY": ("E", "B"), "EY": ("C", "B")}
EXPANDED_STATE = {**STATE, **{p:"I" for p in "IH Y T D N NG K G HH".split()},
                  "S":"J", "Z":"J", "TH":"K", "DH":"K",
                  **{p:"L" for p in "SH ZH CH JH".split()}}


@lru_cache(maxsize=1)
def dictionary():
    result = {}
    for line in DICT.read_text(encoding="utf-8").splitlines():
        cols = line.split()
        if cols and not cols[0].startswith(";;;"):
            key = cols[0].lower().split("(")[0]
            result.setdefault(key, [p.rstrip("012") for p in cols[1:]])
    return result


def normalize_phone(phone):
    return {"Schwa":"AH", "Noise":"?", "SIL":"_"}.get(phone, phone)


def transcript_phones(text, overrides=None):
    text = unicodedata.normalize("NFKC", text).replace("’", "'").lower()
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[.!?;]", text)
    words, phones, corrections, unknown = [], [], [], []
    sentence = 0
    lexicon = dictionary()
    if overrides is None:
        file = ROOT/"pronunciation-overrides.json"
        overrides = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    for token in tokens:
        if token in ".!?;":
            if phones and phones[-1]["phone"] != "_":
                phones.append({"phone":"_", "word_index":None, "weight":1.0})
                sentence += 1
            continue
        alias = overrides.get(token, token)
        if isinstance(alias, str) and alias != token:
            corrections.append({"word":token, "pronunciation_alias":alias})
        if re.fullmatch(r"h+m+|m{2,}", token) and token not in lexicon and token not in overrides:
            pron, source = (["HH", "M"] if token.startswith("h") else ["M"]), "hum"
        else:
            # The text is the authority: every word gets shapes (dictionary, compound, number or spelling rules)
            pron, source = pronounce(token, lexicon, overrides)
        if source in ("compound", "number", "spelling"):
            unknown.append(token)
        if any(p not in STATE and p not in DIPHTHONGS for p in pron):
            raise ValueError(f"Unsupported pronunciation for {token}: {pron}")
        index = len(words)
        # A written hum is a closed-lip vocalization. Keep its pronunciation for
        # alignment, but override the *image* for the whole word (including HH).
        hum = bool(re.fullmatch(r"h+m+|m{2,}",token))
        word = {"word":token, "index":index, "sentence":sentence,"pronunciation":list(pron),
                "pronunciation_source":source}
        if hum:
            word.update(mouth_state_override="A",mouth_override_reason="closed-lip hum")
        words.append(word)
        for phone in pron:
            weight = 1.45 if phone in VOWELS else (.55 if phone in ("P","B","T","D","K","G","Y","HH") else .85)
            entry = {"phone":phone, "word_index":index, "weight":weight}
            if hum:
                entry["state_override"] = "A"
            phones.append(entry)
    # Words the dictionary doesn't have are kept, with shapes from their spelling; they're reported so a
    # pronunciation can be added to pronunciation-overrides.json if the mouth looks wrong.
    corrections.extend({"word":w["word"], "pronunciation_source":w["pronunciation_source"],
                        "pronunciation":w["pronunciation"]} for w in words if w["word"] in set(unknown))
    if phones and phones[-1]["phone"] == "_":
        phones.pop()
    if not words:
        raise ValueError("Transcript contains no supported words")
    return words, phones, corrections


def read_observations(log_text):
    found = re.search(r"Found \d+ sections of voice activity: ([^\r\n]+)", log_text)
    if not found:
        raise ValueError("Rhubarb voice-activity intervals missing; cannot build text timing")
    activity = [(int(a)/100, int(b)/100) for a,b in re.findall(r"(\d+)cs-(\d+)cs", found[1])]
    if not activity:
        raise ValueError("No speech activity detected")
    raw = sorted((float(a),float(b),normalize_phone(p)) for a,b,p in
                 re.findall(r"##rawPhone\[([\d.]+)-([\d.]+)\]: (\w+)", log_text))
    if not raw:
        raise ValueError("Rhubarb raw phone log missing; cannot build text timing")
    observed = []
    for k,(start,end) in enumerate(activity):
        if k:
            observed.append({"start":activity[k-1][1], "end":start, "phone":"_"})
        cursor = start
        for a,b,p in raw:
            lo,hi = max(start,a,cursor), min(end,b)
            if hi <= lo:
                continue
            if lo > cursor+1e-5:
                observed.append({"start":cursor,"end":lo,"phone":"?"})
            observed.append({"start":lo,"end":hi,"phone":p})
            cursor = hi
        if cursor < end:
            observed.append({"start":cursor,"end":end,"phone":"?"})
    return activity, observed


def phone_cost(expected, observed):
    if expected == observed:
        return -2.0 if expected == "_" else 0.
    if "_" in (expected, observed):
        return 3.0
    if observed == "?":
        return .65
    if any(expected in g and observed in g for g in GROUPS):
        return .35
    if expected in VOWELS and observed in VOWELS:
        return .65
    return 1.15


def missing_cost(phone):
    if phone == "_":
        return 4.0
    return 1.8 if phone in VOWELS else .9


def match_sequence(expected, observed):
    """Edit-distance DP permits missing/extra observations without dropping text."""
    n,m = len(expected),len(observed)
    score = np.full((n+1,m+1), np.inf)
    path = np.zeros((n+1,m+1), dtype=np.uint8)
    score[0,0] = 0
    for i in range(1,n+1):
        score[i,0] = score[i-1,0]+missing_cost(expected[i-1]["phone"])
        path[i,0] = 1
    for j in range(1,m+1):
        score[0,j] = score[0,j-1]+.8
        path[0,j] = 2
    for i in range(1,n+1):
        p = expected[i-1]["phone"]
        for j in range(1,m+1):
            q = observed[j-1]["phone"]
            short = .65 if observed[j-1]["end"]-observed[j-1]["start"] < .025 else 0.
            options = (score[i-1,j-1]+phone_cost(p,q)+short,
                       score[i-1,j]+missing_cost(p),
                       score[i,j-1]+(.45 if q == "_" else .8))
            which = int(np.argmin(options))
            score[i,j],path[i,j] = options[which],which
    pairs, missing, extra = [],[],[]
    i,j = n,m
    while i or j:
        step = path[i,j]
        if step == 0:
            pairs.append((i-1,j-1));i-=1;j-=1
        elif step == 1:
            missing.append(i-1);i-=1
        else:
            extra.append(j-1);j-=1
    return list(reversed(pairs)),missing,extra,float(score[n,m])


def map_text_timing(text, log_text, duration, overrides=None):
    words,expected,corrections = transcript_phones(text, overrides)
    activity,observed = read_observations(log_text)
    pairs,missing,extra,cost = match_sequence(expected,observed)
    if len(pairs) < min(2,len(expected)):
        raise ValueError("Too few text/audio anchors; timing is unreliable")
    weights = np.array([p["weight"] for p in expected])
    edges = np.r_[0.,np.cumsum(weights)]
    # Matched centers give time anchors. Unmatched text phones receive a share
    # between neighboring anchors, weighted toward vowels. They are estimates.
    ax,at = [0.],[activity[0][0]]
    for i,j in pairs:
        if phone_cost(expected[i]["phone"],observed[j]["phone"]) >= 3:
            continue
        if expected[i]["phone"] == observed[j]["phone"] == "_":
            ax.extend([edges[i],edges[i+1]])
            at.extend([observed[j]["start"],observed[j]["end"]])
        else:
            ax.append((edges[i]+edges[i+1])/2)
            at.append((observed[j]["start"]+observed[j]["end"])/2)
    ax.append(edges[-1]);at.append(activity[-1][1])
    times = np.interp(edges,ax,at)
    phone_rows = []
    for i,p in enumerate(expected):
        if p["phone"] == "_":
            continue
        row = {**p,"start":float(times[i]),"end":float(times[i+1]),
               "estimated_between_anchors":i in missing}
        phone_rows.append(row)
    merged = cues_for_phones(phone_rows, activity, duration)
    for w in words:
        rows = [p for p in phone_rows if p["word_index"] == w["index"]]
        w.update(start=min(p["start"] for p in rows),end=max(p["end"] for p in rows),phones=rows)
    exact = sum(expected[i]["phone"]==observed[j]["phone"] for i,j in pairs if expected[i]["phone"]!="_")
    report = {"method":"transcript phone sequence + Rhubarb raw-phone/VAD anchors; approximate timing",
              "acoustic_forced_alignment":False,"words":words,"pronunciation_aliases":corrections,
              "expected_phone_count":len(expected),"observed_phone_count":len(observed),
              "paired_anchor_count":len(pairs),"exact_phone_matches":exact,
              "estimated_phone_count":sum(expected[i]["phone"]!="_" for i in missing),
              "unused_observed_count":len(extra),"sequence_cost":cost,
              "activity":activity,"needs_visual_timing_review":True,
              "warning":"Correct transcript shapes do not guarantee correct timestamps. Review new speech."}
    return merged,report


def cues_for_phones(phone_rows, activity, duration, pose_profile="legacy9", keep_phones=False):
    """Mouth cues from timed phones. keep_phones (video mode) records each cue's phone and only merges cues of
    the same phone, so the video mode can pick a video per sound rather than per picture."""
    if pose_profile not in ("legacy9", "expanded13"):
        raise ValueError("Unknown mouth pose profile")
    states = EXPANDED_STATE if pose_profile=="expanded13" else STATE
    cues = []
    for i,row in enumerate(phone_rows):
        phone = row["phone"]
        # The Y glide before a rounded vowel already anticipates lip rounding.
        # Mapping it to generic consonant teeth would make the start of "you"
        # look like S even when the phone alignment itself is correct.
        following = phone_rows[i+1] if i+1 < len(phone_rows) else None
        rounded_glide = (phone == "Y" and following is not None
                         and following["word_index"] == row["word_index"]
                         and following["phone"] in ("UW","OW","UH","AO"))
        for start,end in activity:
            a,b = max(start,row["start"]),min(end,row["end"],duration)
            if b-a <= 1e-6:
                continue
            tag = {"phone":phone} if keep_phones else {}
            if row.get("state_override"):
                cues.append({"start":a,"end":b,"value":row["state_override"],**tag})
            elif rounded_glide:
                next_phone = following["phone"]
                value = DIPHTHONGS[next_phone][0] if next_phone in DIPHTHONGS else states[next_phone]
                cues.append({"start":a,"end":b,"value":value,**tag})
            elif phone in DIPHTHONGS:
                first,last = DIPHTHONGS[phone]
                if b-a >= .08:
                    middle = a+.6*(b-a)
                    cues.extend([{"start":a,"end":middle,"value":first,**tag},
                                 {"start":middle,"end":b,"value":last,**tag}])
                else:
                    cues.append({"start":a,"end":b,"value":first,**tag})
            else:
                cues.append({"start":a,"end":b,"value":states[phone],**tag})
    # Include silence explicitly and merge repeated image holds. No new poses.
    complete,cursor = [],0.
    for cue in sorted(cues,key=lambda c:c["start"]):
        if cue["start"] > cursor+1e-6:
            complete.append({"start":cursor,"end":cue["start"],"value":"X"})
        cue["start"] = max(cursor,cue["start"])
        if cue["end"] > cue["start"]:
            complete.append(cue);cursor=cue["end"]
    if cursor < duration:
        complete.append({"start":cursor,"end":duration,"value":"X"})
    merged = []
    for cue in complete:
        if (merged and merged[-1]["value"] == cue["value"] and merged[-1].get("phone") == cue.get("phone")
                and abs(merged[-1]["end"]-cue["start"]) < 1e-5):
            merged[-1]["end"] = cue["end"]
        else:
            merged.append(dict(cue))
    return merged


def phone_decoder():
    """PocketSphinx's Decoder: the installed package (pip, any Python), else the copy bundled in tools/ (built for
    Python 3.11)."""
    import sys
    try:
        from pocketsphinx import Decoder
    except ImportError:
        package = ROOT/"tools/alignment-python"
        if str(package) not in sys.path:
            sys.path.insert(0,str(package))
        try:
            from pocketsphinx import Decoder
        except ImportError as exc:
            raise RuntimeError("Phone timing needs PocketSphinx: pip install pocketsphinx") from exc
    return Decoder


def refine_phone_timing(report, audio_path):
    """Refine each text sentence in its detected interval with existing PS model.

    bestpath=False is important: the best-path search produced incomplete word
    segmentation and failed the phone pass in our Windows 5.1.1 tests.
    """
    import subprocess
    import time
    import imageio_ffmpeg
    start = time.perf_counter()
    Decoder = phone_decoder()
    decoder = Decoder(lm=None,samprate=16000,loglevel="ERROR",bestpath=False,
                      beam=1e-80,wbeam=1e-60,pbeam=1e-60)
    for word in report["words"]:
        if not decoder.lookup_word(word["word"]):
            decoder.add_word(word["word"]," ".join(word["pronunciation"]),False)
    pcm = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(audio_path),
                                   "-f","s16le","-ar","16000","-ac","1","pipe:1"])
    output_words, segments = [],[]
    for sentence in sorted({w["sentence"] for w in report["words"]}):
        words = [w for w in report["words"] if w["sentence"]==sentence]
        first = max(0,round((words[0]["start"]-.04)*16000))
        last = min(len(pcm)//2,round((words[-1]["end"]+.04)*16000))
        clip = pcm[first*2:last*2]
        text = " ".join(w["word"] for w in words)
        try:
            decoder.set_align_text(text)
            decoder.start_utt();decoder.process_raw(clip,full_utt=True);decoder.end_utt()
            decoder.set_alignment()
            decoder.start_utt();decoder.process_raw(clip,full_utt=True);decoder.end_utt()
        except RuntimeError as exc:
            raise ValueError(f"Phoneme alignment failed for sentence {sentence+1}: {text}. "
                             "No estimated phone timing was silently substituted.") from exc
        # Copy values while native alignment iterators are alive. Retaining the
        # C-backed entries in a Python list leaves invalid iterator pointers.
        aligned = []
        for w in decoder.get_alignment():
            if w.name.startswith("<"):
                continue
            record = {"name":w.name,"phones":[]}
            for p in w:
                record["phones"].append({"name":p.name,"start":p.start,"duration":p.duration})
            aligned.append(record)
        got = [re.sub(r"\(\d+\)$","",w["name"]) for w in aligned]
        if got != [w["word"] for w in words]:
            raise ValueError("Aligned word sequence differs from transcript; check matching audio/text")
        refined_words = []
        for old,word in zip(words,aligned):
            phones = []
            for p in word["phones"]:
                if p["duration"] <= 0:
                    continue
                phone = normalize_phone(re.sub(r"\d", "", p["name"]))
                if phone == "_":
                    continue
                if phone not in STATE and phone not in DIPHTHONGS:
                    raise ValueError(f"Unmapped aligned phone: {phone}")
                entry = {"phone":phone,"word_index":old["index"],"start":first/16000+p["start"]/100,
                         "end":first/16000+(p["start"]+p["duration"])/100,"estimated_between_anchors":False}
                if old.get("mouth_state_override"):
                    entry["state_override"] = old["mouth_state_override"]
                phones.append(entry)
            if not phones:
                raise ValueError(f"No aligned phonemes for {old['word']}")
            refined_words.append({**old,"start":phones[0]["start"],"end":phones[-1]["end"],"phones":phones,
                                  "timing_source":"acoustic_phone_alignment"})
        active = sum(max(0,min(b,last/16000)-max(a,first/16000)) for a,b in report["activity"])
        covered = sum(max(0,min(p["end"],b)-max(p["start"],a))
                      for w in refined_words for p in w["phones"] for a,b in report["activity"])
        coverage = covered/active if active else 0.
        # A successful alignment can still mistake voiced audio for silence.
        # Keep the original timing guide for that sentence, label it explicitly.
        fallback = coverage < .8
        if fallback:
            for w in words:
                output_words.append({**w,"timing_source":"estimated_from_rhubarb_anchors",
                                     "phones":[{**p,"estimated_between_anchors":True} for p in w["phones"]]})
        else:
            output_words.extend(refined_words)
        segments.append({"sentence":sentence,"audio_start":first/16000,"audio_end":last/16000,"text":text,
                         "aligned_speech_coverage":coverage,"used_estimated_timing":fallback})
    return {**report,"method":"Rhubarb timing anchors + exact transcript sentences + PocketSphinx phone alignment",
            "acoustic_forced_alignment":True,"coarse_words":report["words"],"words":output_words,
            "sentence_windows":segments,"refinement_seconds":time.perf_counter()-start,
            "estimated_phone_count":sum(p["estimated_between_anchors"] for w in output_words for p in w["phones"]),
            "estimated_sentence_count":sum(s["used_estimated_timing"] for s in segments),"bestpath":False,
            "warning":"All supplied words are retained. Low-coverage sentences use explicitly marked approximate timing; review new speech."}
