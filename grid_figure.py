# Generate Figure 3 (D = 5, n = 10 parity staircase) directly from grid.py using Matplotlib.
import sys,runpy
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.7,'pdf.fonttype':42})
g=runpy.run_path(str(Path(__file__).with_name('grid.py')))
d=5
log=g['tight'](3,d,2*d)
losses=g['solve'](3,d,log)
assert losses==list(range(0,9,2))
thresholds=[t[0][1]-1 for r,t in log[1:]]
a=[sum(t>=d-1-h for t in thresholds) for h in range(d)]
b=[int(z>0) for z in a]
assert [i-j for i,j in zip(a,b)]==losses
fig,ax=plt.subplots(figsize=(5.6,2.06))
fig.subplots_adjust(left=.39,right=.954,top=.79,bottom=.24)
for h,u in enumerate(losses):
    ax.hlines(h,0,u,color='#86959e',lw=.72)
    ax.plot(u,h,'o',ms=5.4,color='#00597c',clip_on=False)
    for x,z in zip([-.60,-.39,-.20],[h,a[h],b[h]]):
        ax.text(x,h,str(z),ha='center',va='center',transform=ax.get_yaxis_transform())
for x,t in zip([-.60,-.39,-.20],['Score h','Forced','Free']):
    ax.text(x,1.115,t,ha='center',transform=ax.transAxes)
ax.text(.5,1.115,'Net loss in agreements',ha='center',transform=ax.transAxes)
ax.set(xlim=(-.12,8.12),ylim=(4.6,-.5),xticks=range(9),yticks=[])
for s in ax.spines.values():s.set_visible(False)
ax.tick_params(length=0)
ax.set_axisbelow(True)
ax.grid(axis='x',color='#d7dfe3',lw=.52)
fig.savefig(sys.argv[1],metadata={'CreationDate':None,'ModDate':None})
