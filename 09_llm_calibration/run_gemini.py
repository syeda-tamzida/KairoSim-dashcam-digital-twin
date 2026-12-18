"""Ask Gemini models the calibration questions (prompt.md) with NO web search, and save each answer.

Run in Anaconda Prompt, from the folder that holds this file and prompt.md:

    pip install google-genai
    set GEMINI_API_KEY=<your key>          (Windows; the key lives only in this window)
    python run_gemini.py --list            (shows the model names your key can use)
    python run_gemini.py gemini-2.5-pro gemini-2.5-flash

Each model is asked REPEATS times in fresh requests (to see how consistent it is). Answers go to
predictions/<model>_run<k>.json with the exact prompt hash, time and settings. No tools are enabled, so the
model cannot search the web.
"""
import os, sys, json, re, hashlib, datetime, time

REPEATS = 3
HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = open(os.path.join(HERE, 'prompt.md'), encoding='utf-8').read()
PROMPT_SHA = hashlib.sha256(open(os.path.join(HERE, 'prompt.md'), 'rb').read()).hexdigest()

try:
    from google import genai
    from google.genai import types
except ImportError:
    sys.exit('First run:  pip install google-genai')

key = os.environ.get('GEMINI_API_KEY')
if not key:
    sys.exit('Set your key first, in this window:  set GEMINI_API_KEY=<your key>')
client = genai.Client(api_key=key)

if len(sys.argv) < 2 or sys.argv[1] == '--list':
    print('Models your key can use for text generation:')
    for m in client.models.list():
        if 'generateContent' in (getattr(m, 'supported_actions', None) or []):
            print('  ', m.name.replace('models/', ''))
    sys.exit(0)


def extract_json(text):
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip(), flags=re.S)
    i, j = t.find('{'), t.rfind('}')
    return json.loads(t[i:j + 1])


os.makedirs(os.path.join(HERE, 'predictions'), exist_ok=True)
for model in sys.argv[1:]:
    for k in range(1, REPEATS + 1):
        out = os.path.join(HERE, 'predictions', f'{model}_run{k}.json')
        if os.path.exists(out):
            print('already done:', out); continue
        for attempt in range(3):
            try:
                r = client.models.generate_content(model=model, contents=PROMPT,
                                                   config=types.GenerateContentConfig(temperature=1.0))   # no tools: no search
                ans = extract_json(r.text)
                break
            except Exception as e:
                print(f'{model} run {k}: attempt {attempt + 1} failed ({type(e).__name__}: {str(e)[:120]})')
                time.sleep(20)
        else:
            open(out.replace('.json', '_FAILED.txt'), 'w', encoding='utf-8').write(getattr(r, 'text', '') if 'r' in dir() else '')
            continue
        ans['model_requested'] = model
        ans['conditions'] = (f'Gemini API, no tools (no web search), temperature 1.0, fresh request, run {k} of {REPEATS}, '
                             f'{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}, prompt sha256 {PROMPT_SHA}')
        ans['raw_response'] = r.text
        json.dump(ans, open(out, 'w', encoding='utf-8'), indent=1)
        print('saved', out)
        time.sleep(5)          # stay inside the free tier's rate limit
print('Done. Tell Claude the files are in the predictions folder.')
