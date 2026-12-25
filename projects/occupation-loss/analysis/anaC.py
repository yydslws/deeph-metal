import json,sys,glob,random
random.seed(0); R=[json.loads(l) for f in glob.glob(sys.argv[1]+'/*.jsonl') for l in open(f)]
runs=['C_L0_s0','C_L2_s0','C_L3gg_s0']; par=lambda r:r['sid'].rsplit('_',1)[0]
def g(run,sp): return {r['sid']:r for r in R if r['run']==run and r['split']==sp}
mean=lambda v:sum(v)/len(v)
for sp in('train','val'):
    com=set.intersection(*[set(g(x,sp)) for x in runs]); print('\n##',sp,'n',len(com),'parents',len({c.rsplit('_',1)[0] for c in com}))
    if not com: continue
    for x in runs:
        d=g(x,sp); q=[d[s] for s in sorted(com)]
        print('%-10s H_MAE %.3f RMSE %.2f on %.2f off %.3f | V_rms %.2f meV'%(x[2:-3],*[mean([r[k] for r in q]) for k in('H_MAE','H_RMSE','H_MAE_on','H_MAE_off','V_rms')]))
        for k in('E_W','E_occ','E_pop','E_DOS'): print('   %-6s'%k,'  '.join('%s %.4g'%(v,mean([r[v][k] for r in q])) for v in('full','no_site','only_site','on_dft','off_dft')))
        t={k:mean([r['resp'][k] for r in q]) for k in('diag','near','nearfar','far')}; T=sum(t.values()); print('   resp sqrt %.4f'%T**.5,' '.join('%s %.0f%%'%(k,100*v/T) for k,v in t.items()))
    a,b=g('C_L3gg_s0',sp),g('C_L0_s0',sp); ps=sorted({s.rsplit('_',1)[0] for s in com})
    for k in('E_W','E_occ','E_DOS','E_pop'):
        F=lambda P:100*(mean([a[s]['full'][k] for p in P for s in com if s.rsplit('_',1)[0]==p])/mean([b[s]['full'][k] for p in P for s in com if s.rsplit('_',1)[0]==p])-1)
        z=sorted(F([random.choice(ps) for _ in ps]) for _ in range(1000)); print('L3gg vs L0 %s %+.1f%% [%.1f,%.1f]'%(k,F(ps),z[25],z[974]))
