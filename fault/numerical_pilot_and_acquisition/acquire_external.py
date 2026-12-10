from pathlib import Path
import argparse, requests, numpy as np, json, hashlib
p=argparse.ArgumentParser();p.add_argument('--f3',action='store_true');p.add_argument('--thrust',action='store_true');p.add_argument('--flower',action='store_true');p.add_argument('--large',action='store_true');a=p.parse_args();root=Path(__file__).parent/'external_downloads';root.mkdir(exist_ok=True)
def zenodo(record,folder,select):
    folder.mkdir(parents=True,exist_ok=True);resp=requests.get(f'https://zenodo.org/api/records/{record}',timeout=60);resp.raise_for_status();meta=resp.json();(folder/'zenodo_record.json').write_text(json.dumps(meta,indent=2))
    for f in meta['files']:
        name=Path(f['key']).name
        if not select(name):continue
        path=folder/name;tmp=path.with_suffix(path.suffix+'.part'); print('Downloading',name, f.get('size'))
        with requests.get(f['links']['self'],stream=True,timeout=(30,120)) as r:
            r.raise_for_status(); h=hashlib.md5()
            with tmp.open('wb') as out:
                for block in r.iter_content(1024*1024):out.write(block);h.update(block)
        if tmp.stat().st_size!=f['size'] or (f.get('checksum','').startswith('md5:') and h.hexdigest()!=f['checksum'][4:]):raise ValueError('size/checksum mismatch')
        tmp.replace(path)
if a.f3:
    from modelscope.hub.file_download import dataset_file_download
    f=dataset_file_download('douyimin/CIG-Bench-Dataset','FaultMetricData/F3-GT.npz'); d=root/'09_polygonal';d.mkdir(exist_ok=True)
    with np.load(f,allow_pickle=False) as data:
        v=data['seis_polyfault'];assert v.ndim==3;np.save(d/'seismic_3d.npy',v);np.save(d/'seismic_2d.npy',v[:,v.shape[1]//2,:]);np.save(d/'horizontal_2d.npy',v[v.shape[0]//2]);(d/'metadata.json').write_text(json.dumps({'source':'FaultMetricData/F3-GT.npz','key':'seis_polyfault','axis_order':'z,y,x (repository t,h,w)','class_scope':'survey-level polygonal system; not voxel class labels','available_npz_keys':list(data.keys())},indent=2))
if a.thrust:
    import segyio
    d=root/'03_thrust_study_region';zenodo(22070539,d,lambda n:n=='inline600.segy' or (a.large and n=='400_500.segy') or n in ('README_data.md','LICENSE','SHA256SUMS.txt'))
    for f in d.glob('*.segy'):
        with segyio.open(str(f),'r',ignore_geometry=False) as s:
            cube=segyio.tools.cube(s);assert cube.ndim==3
            np.save(d/(f.stem+'_3d_iline_xline_sample.npy'),cube); idx=int(np.argmin(abs(np.asarray(s.ilines)-600))) if f.stem=='inline600' else len(s.ilines)//2;np.save(d/(f.stem+'_2d_sample_xline.npy'),cube[idx].T);np.savez(d/(f.stem+'_axes.npz'),iline=np.asarray(s.ilines),xline=np.asarray(s.xlines),samples=np.asarray(s.samples));
if a.flower:
    zenodo(20130881,root/'flower_subtype_unverified',lambda n:True)
