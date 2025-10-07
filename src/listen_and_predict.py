import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import re
import ast
import subprocess
from pathlib import Path
import sounddevice as sd
from scipy.io.wavfile import write
import torch
import whisper
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

AUDIO_FILE = "mic_input.wav"
DURATION = 5
SAMPLE_RATE = 16000
DEVICE = torch.device("cpu")


def _find_tinyllama_cache_or(path_hint: str) -> Path:
    if path_hint and Path(path_hint).is_dir():
        return Path(path_hint)
    hf_root = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    candidates = list(hf_root.glob("models--TinyLlama--TinyLlama-1.1B-Chat-v1.0*"))
    if not candidates:
        raise FileNotFoundError(
            "Base TinyLlama bulunamadı. VOICEBOT_BASE_DIR ile yol ver veya önce indir."
        )
    for c in candidates:
        for snap in (c / "snapshots").glob("*"):
            if (snap / "config.json").is_file():
                return snap
    raise FileNotFoundError("HF cache içinde TinyLlama snapshot bulunamadı.")


def _load_llm():
    here = Path(__file__).resolve().parent

    base_env = os.getenv("VOICEBOT_BASE_DIR", "")
    base_dir = _find_tinyllama_cache_or(base_env)

    adapter_dir = os.getenv(
        "VOICEBOT_MODEL_DIR", str(here.parent / "models" / "fine_tuned_tinyllama")
    )
    adapter_dir = Path(adapter_dir)

    print(f"[BASE_DIR]    {base_dir}")
    print(f"[ADAPTER_DIR] {adapter_dir if adapter_dir.is_dir() else '(yok)'}")

    tok = AutoTokenizer.from_pretrained(
        str(base_dir), local_files_only=True, trust_remote_code=False
    )
    base = AutoModelForCausalLM.from_pretrained(
        str(base_dir), local_files_only=True, trust_remote_code=False
    ).to(DEVICE)

    if adapter_dir.is_dir():
        mdl = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        mdl.eval()
        return tok, mdl
    else:
        base.eval()
        return tok, base


def record_audio(filename, duration, samplerate):
    rec = sd.rec(
        int(samplerate * duration), samplerate=samplerate, channels=1, dtype="int16"
    )
    sd.wait()
    write(filename, samplerate, rec)


def transcribe_audio(filename):
    model = whisper.load_model("small", device=str(DEVICE))
    result = model.transcribe(filename, language="tr")
    return result["text"].strip()


ALIASES = {
    "open_browser": re.compile(
        r"(tarayıcıy[ıi] aç|browser|chrome|edge|youtube|site[yi] aç)", re.I
    ),
    "search_google": re.compile(r"(google|ara|aram[aı])", re.I),
    "launch_vscode": re.compile(
        r"(vscode|code editor|kod edit[öo]r[üu]|visual studio code)", re.I
    ),
    "launch_discord": re.compile(r"(discord)", re.I),
    "open_spotify": re.compile(r"(spotify)", re.I),
    "launch_steam": re.compile(r"(steam)", re.I),
    "launch_lol": re.compile(r"(league|lol)", re.I),
    "open_folder": re.compile(r"(klas[öo]r[üu] aç|dosya konumu|folder)", re.I),
}


def _first_call_like(text: str) -> str | None:
    m = re.search(r"([A-Za-z_]\w*)\s*\((.*?)\)", text, re.S)
    return f"{m.group(1)}({m.group(2).strip()})" if m else None


def _normalize_prediction_fallback(user_text: str, model_text: str) -> str:
    low = user_text.lower()
    for func, pat in ALIASES.items():
        if pat.search(low):
            return f"{func}()"
    lowm = model_text.lower()
    for func, pat in ALIASES.items():
        if pat.search(lowm):
            return f"{func}()"
    raise ValueError(f"Geçersiz model çıktısı: {model_text!r}")


def predict_command(text: str) -> str:
    tok, mdl = _load_llm()

    allowed = ", ".join(sorted(command_map.keys()))
    sys_prompt = (
        "You are a command mapper. "
        f"Allowed functions: {allowed}. "
        "Return exactly ONE Python-like call on a single line. No prose."
    )

    try:
        prompt = tok.apply_chat_template(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        prompt = f"[SYSTEM]\n{sys_prompt}\n[USER]\n{text}\n[ASSISTANT]\n"

    input_ids = tok(prompt, return_tensors="pt").input_ids.to(DEVICE)
    out = mdl.generate(
        input_ids,
        max_new_tokens=48,
        do_sample=False,
        eos_token_id=getattr(tok, "eos_token_id", None),
        repetition_penalty=1.05,
    )
    decoded = tok.decode(out[0], skip_special_tokens=True)

    call = _first_call_like(decoded)
    if call:
        return call
    return _normalize_prediction_fallback(text, decoded)


def open_browser(url=None):
    if not url:
        url = "https://www.google.com"
    os.system(f'start "" "{url}"')


def search_google(query):
    os.system(f'start "" "https://www.google.com/search?q={query}"')


def launch_vscode():
    exe = os.path.join(
        os.getenv("LOCALAPPDATA", ""), "Programs", "Microsoft VS Code", "Code.exe"
    )
    subprocess.Popen([exe])


def launch_discord():
    exe = os.path.join(os.getenv("LOCALAPPDATA", ""), "Discord", "Update.exe")
    subprocess.Popen([exe, "--processStart", "Discord.exe"])


def open_spotify(_genre=None):
    exe = os.path.join(os.getenv("APPDATA", ""), "Spotify", "Spotify.exe")
    subprocess.Popen([exe])


def launch_steam():
    exe = r"C:\Program Files (x86)\Steam\Steam.exe"
    subprocess.Popen([exe])


def launch_lol():
    exe = r"C:\Riot Games\League of Legends\LeagueClient.exe"
    subprocess.Popen([exe])


def shutdown_pc():
    os.system("shutdown /s /t 3")


def open_folder(path):
    os.startfile(path)


command_map = {
    "open_browser": open_browser,
    "search_google": search_google,
    "launch_vscode": launch_vscode,
    "launch_discord": launch_discord,
    "open_spotify": open_spotify,
    "launch_steam": launch_steam,
    "launch_lol": launch_lol,
    "shutdown_pc": shutdown_pc,
    "open_folder": open_folder,
}


def _smart_split_args(raw: str) -> list[str]:
    parts = [p for p in re.split(r",(?![^\(\[]*[\]\)])", raw)]
    return [p.strip() for p in parts if p.strip()]


def _quote_if_needed(s: str) -> str:
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        return s
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", s) or s in ("True", "False"):
        return s
    return repr(s)


def _parse_args(args_str: str):
    if not args_str:
        return []
    try:
        return ast.literal_eval("[" + args_str + "]")
    except Exception:
        pass
    parts = _smart_split_args(args_str)
    quoted = [_quote_if_needed(p) for p in parts]
    return ast.literal_eval("[" + ",".join(quoted) + "]")


def run_command(predicted: str):
    m = re.search(r"([A-Za-z_]\w*)\s*\((.*)\)\s*$", predicted, re.S)
    if not m:
        print("[RUN] Komut formatı hatalı:", predicted)
        return
    name, args_str = m.group(1), m.group(2).strip()
    func = command_map.get(name)
    if not func:
        print("[RUN] Tanımsız komut:", name)
        return
    try:
        args = _parse_args(args_str)
    except Exception as e:
        print("[RUN] Argüman ayrıştırma hatası:", e)
        args = []
    try:
        print(f"[RUN] {name}({', '.join(map(repr, args))})")
        func(*args)
    except Exception as e:
        print("[RUN] Komut çalıştırılamadı:", e)


if __name__ == "__main__":
    record_audio(AUDIO_FILE, DURATION, SAMPLE_RATE)
    t = transcribe_audio(AUDIO_FILE)
    print("[ASR]", t)
    p = predict_command(t)
    print("[PRED]", p)
    run_command(p)
