import json,struct,sys,requests,numpy as np,os
repo,fn,tname,out=sys.argv[1:5]
url=f"https://huggingface.co/{repo}/resolve/main/{fn}"
s=requests.Session()
h=s.get(url,headers={"Range":"bytes=0-7"},allow_redirects=True); n=struct.unpack("<Q",h.content)[0]
hdr=json.loads(s.get(url,headers={"Range":f"bytes=8-{8+n-1}"}).content)
m=hdr[tname]; a,b=m["data_offsets"]; print(tname,m["dtype"],m["shape"],(b-a)/1e9,"GB",flush=True)
with s.get(url,headers={"Range":f"bytes={8+n+a}-{8+n+b-1}"},stream=True) as r, open(out,"wb") as f:
    for c in r.iter_content(1<<24): f.write(c)
json.dump({"dtype":m["dtype"],"shape":m["shape"]},open(out+".json","w"))
print("done",os.path.getsize(out))
