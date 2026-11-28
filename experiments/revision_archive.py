"""Content-preserving source archives, including uncommitted/new training files."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from experiments.revision_provenance import training_source_manifest
from experiments.run_revision_pilot import file_hash,json_write


def archive_training_source(output, expected=None):
    output=Path(output).resolve()
    if (ROOT/'exp/revision_access_41572').resolve() not in output.parents:
        raise ValueError('archive must be under revision evidence root')
    if output.exists():
        raise FileExistsError('immutable archive already exists')
    source=training_source_manifest()
    if expected is not None and source['source_sha256']!=expected:
        raise ValueError('current training source differs from run source')
    payloads={}
    for relative,digest in source['source_sha256'].items():
        payload=(ROOT/relative).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=digest:
            raise RuntimeError('source changed while archiving: '+relative)
        payloads[relative]=payload
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for relative,payload in payloads.items():
            archive.writestr(relative,payload)
        archive.writestr('training_source_manifest.json',json.dumps(source,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('archive CRC check failed')
        for relative,digest in source['source_sha256'].items():
            if hashlib.sha256(archive.read(relative)).hexdigest()!=digest:
                raise RuntimeError('archive content differs: '+relative)
    result={'archive':str(output),'sha256':file_hash(output),
            'source_files':len(payloads),'source':source,
            'includes_dirty_and_untracked_source_content':True}
    json_write(output.with_suffix('.json'),result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run-manifest',type=Path)
    args=parser.parse_args()
    expected=None
    if args.run_manifest:
        expected=json.loads(args.run_manifest.read_text(encoding='utf-8'))['source_sha256']
    result=archive_training_source(args.output,expected)
    print(json.dumps({'archive':result['archive'],'sha256':result['sha256'],'source_files':result['source_files']}))


if __name__=='__main__':
    main()
