import os, subprocess, sys
PACKAGES=["numpy","onnxruntime","soundfile","sounddevice","phonemizer","espeaking-loader"]
subprocess.run([sys.executable,"-m","pip","install","-q","--disable-pip-version-check",*PACKAGES])
import json, re, time, urllib.request,zipfile
import espeakng_loader
import numpy as np
import onnxruntime
import soundfile
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper

MODEL_URL = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_kitten-tts-micro-ee18.zip"    # Codingal's shared Module 6 voice model (36 MB, first run only)
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("M6_MODELS", os.path.join(HERE, "models"))
MODEL = os.path.join(MODELS, "kitten-tts-micro")                # Kitten TTS micro 0.8: 8 voices, 24,000 numbers a second
RATE, PAUSE = 24000, 0.4                                        # the voice's sample rate; a 0.4 s breath after each sentence
SPEEDS = {"slow": 0.8, "normal": 1.0, "fast": 1.3}
END = r"(?<=[.!?])\s+"                                         # where a sentence ends: the spaces straight after . ! or ?
FILE = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else None
TEST = "--test" in sys.argv                                     # --test: no questions and no sound, just print and save

if not os.path.exists(os.path.join(MODEL, "config.json")):      # first run only: download the model, then work offline
    print("First run: downloading the voice model (36 MB). Please wait...")
    zipfile.ZipFile(urllib.request.urlretrieve(MODEL_URL)[0]).extractall(MODELS)
EspeakWrapper.set_library(espeakng_loader.get_library_path())   # espeak-ng: installed by pip, it knows how English words sound
EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
PHONEMES = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
SYMBOLS = "$;:,.!?¡¿—…\"«»\"\" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" \
          "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
TOKEN = {symbol: number for number, symbol in enumerate(SYMBOLS)}   # Kitten TTS 0.8's list: every symbol has a number
CONFIG = json.load(open(os.path.join(MODEL, "config.json")))
VOICES = np.load(os.path.join(MODEL, "voices.npz"))             # each voice: 400 style vectors of 256 numbers
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)   # the AI uses half the cores
options.log_severity_level = 3
kitten = onnxruntime.InferenceSession(os.path.join(MODEL, CONFIG["model_file"]), options)



def speak(sentence,voice,speed):
    sounds=PHONEMES.phonemize([sentence])[0]
    sounds="".join(re.findall(r"\w+|[^\w\s]",sounds))
    ids=[0]+[TOKEN[s] for s in sounds if s in TOKEN]+[0]
    style=VOICES[CONFIG["voice_aliases"][voice]][min(len(sentence),399)][None]
    wave, lengths=kitten.run(None,{"input_ids":np.array([ids],np.int64),"style":style,speed:np.array([speed],np.float32)})
    return sounds,ids,wave[:-5000]

def narrate(story, voice, speed):                   # reads the story sentence by sentence, with a breath after each
    sentences = [s.strip() for s in re.split(END, story) if s.strip()]   # cut at every END, drop empty pieces
    book = []
    for number, sentence in enumerate(sentences, 1):
        sounds, ids, wave = speak(sentence, voice, speed)
        book += [wave, np.zeros(int(RATE * PAUSE), np.float32)]   # the sentence, then a short silence
        print("[%d] %s\n    speech sounds: %s\n    %d tokens -> %.1f s of speech" % (number, sentence, sounds[:70], len(ids), len(wave) / RATE))
    return np.concatenate(book) if book else np.zeros(RATE, np.float32)


print("STORY NARRATOR  voices:", ", ".join(CONFIG["voice_aliases"]))
if TEST:
    voice, pace = "Luna", "normal"
else:
    voice = input("Pick a voice (Enter = Luna): ").strip().title()
    voice = voice if voice in CONFIG["voice_aliases"] else "Luna"
    pace = input("Speed: slow, normal or fast (Enter = normal): ").strip().lower()
    pace = pace if pace in SPEEDS else "normal"
if FILE:
    story = open(FILE, encoding="utf-8").read()
else:
    print("Type or paste your story. Press Enter on an empty line when you finish:")
    story = " ".join(iter(input, ""))
print("Voice %s, speed %s (%.1f)" % (voice, pace, SPEEDS[pace]))
start = time.time()
audio = narrate(story, voice, SPEEDS[pace])
name = "audiobook_%s.wav" % voice.lower()
soundfile.write(os.path.join(HERE, name), audio, RATE)
print("Made %.1f s of audio in %.1f s. Saved %s" % (len(audio) / RATE, time.time() - start, name))
if not TEST:
    import sounddevice
    print("Playing it now...")
    sounddevice.play(audio, RATE)
    sounddevice.wait()
