"""Pack only reproducible sources and deliberate evaluation outputs, never user state."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import os
import json

root = Path(__file__).resolve().parents[1]
os.chdir(root)
out = Path('delivery')
out.mkdir(exist_ok=True)
archive = out / 'GreenWise课程材料.zip'
source = ['README.md', '.gitignore', 'start.cmd', 'index.html', 'app.css', 'app.js', 'server.js', 'keys.js', 'agent.js', 'chat.js', 'environment.js', 'exports.js', 'memory.js', 'vision.js', 'weather.js', 'safety.test.js', 'fetch_data.py', 'requirements.txt']
for folder in ['evaluation', 'vision', 'knowledge', 'delivery_tools']:
    for suffix in ['*.py', '*.js', '*.json', '*.txt']:
        source.extend(str(p) for p in Path(folder).glob(suffix))
paths = [Path(p) for p in source]
for sub in ['data/split.csv','data/source.json','data/external.csv','data/negative/sources.csv','artifacts/knowledge/doc-vectors.json']:
    if Path(sub).is_file(): paths.append(Path(sub))
for sub in ['artifacts/vision', 'evaluation/fixtures', 'eval-output']:
    paths.extend(p for p in Path(sub).glob('*') if p.suffix in {'.json','.png','.csv','.jpg','.jsonl'} and p.is_file())
paths += [Path('artifacts/vision/best.pt'),Path('artifacts/vision/case_library.npz')]
for p in paths:
    if not p.is_file() or not p.resolve().is_relative_to(root) or p.is_symlink():
        raise ValueError(p)
with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=4) as z:
    for p in sorted(set(paths)):
        z.write(p,'GreenWise/'+p.as_posix(),ZIP_STORED if p.suffix in {'.npz','.pt','.jpg','.png'} else ZIP_DEFLATED)
    for p in [out/'GreenWise项目报告.docx',out/'GreenWise演示.mp4']:
        z.write(p,p.name,ZIP_STORED)
with ZipFile(archive) as z:
    assert z.testzip() is None
    assert not any('/.local/' in n or n.endswith(('.key','.sqlite')) for n in z.namelist())
    print(archive,len(z.namelist()),round(archive.stat().st_size/1048576,1),'MiB')
