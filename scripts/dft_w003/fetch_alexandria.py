"""Download Alexandria PBE structures (CC-BY 4.0) in Al-Cu-Ti-V-Nb, hull distance < 0.1 eV/atom, at most 24 sites -> alex.json."""
import json,urllib.request,urllib.parse,time,itertools
from concurrent.futures import ThreadPoolExecutor
C=["Al","Cu","Ti","V","Nb"]; B="https://alexandria.icams.rub.de/pbe/v1/structures"; F="chemical_formula_reduced,nsites,lattice_vectors,cartesian_site_positions,species_at_sites,elements,_alexandria_hull_distance,_alexandria_space_group,_alexandria_magnetization,_alexandria_band_gap"
def get(u):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"python-urllib"}),timeout=40) as r: return json.load(r)
        except Exception as e: err=e; time.sleep(2*k+1)
    raise err
def one(sys_):
    flt=" AND ".join(['elements HAS ALL '+",".join(f'"{e}"' for e in sys_),f"nelements={len(sys_)}","nsites<=24","_alexandria_hull_distance<0.1"]); u=B+"?"+urllib.parse.urlencode(dict(filter=flt,page_limit=100,response_fields=F)); out=[]
    while u: d=get(u); out+=d["data"]; n=d.get("links",{}).get("next"); u=(n["href"] if isinstance(n,dict) else n) if d["meta"].get("more_data_available") else None
    return sys_,out
S=[c for n in (1,2,3,4) for c in itertools.combinations(C,n)]
with ThreadPoolExecutor(4) as ex: R=list(ex.map(one,S))
print({"-".join(s):len(o) for s,o in R}); json.dump([x for _,o in R for x in o],open("alex.json","w"))
