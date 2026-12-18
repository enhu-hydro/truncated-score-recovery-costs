"""Rebuild numerical tables and three vector figures. Run on verified inputs.

python -I -B exhibits.py regenerated
No random seeds, inferred scores, site packages other than Matplotlib/NumPy or remote files.
"""
from pathlib import Path
import csv,sys,json,argparse
from fractions import Fraction as F
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
if not __debug__:
    raise RuntimeError("Run without -O.")
ROOT=Path(__file__).resolve().parent
LOG=ROOT/'log'
sys.path[:0]=[str(ROOT),str(LOG)]
import archive_tables as archive
import derive,distinct,gaps,matching as proof

def obj(p):
    return json.loads(p.read_bytes())

def source_data():
    box=derive.Certificate(obj(LOG/'ordinary.json'),431)
    assert box.paths=={1:list(zip(proof.L1,proof.P1)),4:list(zip(proof.L4,proof.P4))}
    assert box.cuts==proof.profiles and sorted(box.retained)==proof.core
    small=proof.read_part([LOG/'examples'/'actual_22.json'])
    sufficient=proof.read_part([LOG/'examples'/'actual_38.json'])
    refs=proof.read_part([LOG/'nine.json'])
    comp=proof.read_part([LOG/'thirty.json'])
    full={**refs,**comp}
    assert all(full[u]==t for group in (small,sufficient) for u,t in group.items())
    sel=obj(ROOT/'identification'/'observed'/'top4.json')
    external={u:F(t[box.h[u]]) for u,t in sel['kept']}
    old={r['record']:(int(r['minimum']),int(r['maximum'])) for r in archive.log_rows('intervals')}
    def cost(seen):
        x=box.ranges(seen)
        assert x==proof.interval(seen)
        return x[-1]
    assert cost(full)==old['full']==(112,112)
    assert len(external)==len(sufficient)==38 and len(refs)==9 and len(small)==22
    cases=[('Top four',cost({})),('38 scores alone',cost(external)),('38 plus lists',old['top4']),
           ('9 reference scores',cost(refs)),('22 to prove >100',cost(small)),('38 for exact cost',cost(sufficient))]
    assert [t for lab,t in cases]==[(79,117),(83,117),(89,117),(87,117),(101,117),(112,112)]
    return box,cases

def build_tables(box,out):
    archive.build(out)
    tab=out/'tables'
    def emit(name,lines):
        (tab/(name+'.tex')).write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in lines),
                                            encoding='ascii',newline='\n')
    scale=2**26
    def scaled(x):
        t=x*scale
        assert t.denominator==1
        return t.numerator
    cert=[]
    for j in box.starts:
        for w,path in box.paths[j]:
            nodes=[box.r[u] for u in path]+[box.i]
            name=r'$\to$'.join(map(str,nodes))
            cert.append((name,', '.join(map(str,path)),scaled(w)))
    emit('pathweights',cert)
    cap=[]
    for p,q in sorted(box.retained):
        E,dist=proof.prove_cap(p,q)
        assert all(box.dist(E-{431})[i,2][0]==w for i,w in zip((0,1,3,4),dist))
        cap.append((p,q,*map(scaled,dist)))
    emit('profiles',cap)
    records=archive.verified('bounds')[:-1]
    assert len(records)==10
    grouped={(r['condition'][0],r['condition'].split('-')[1]):r for r in records}
    summary=[]
    for g in ['Actor','Amazon','Cora','PubMed','WikiCS']:
        line=[g if g!='Amazon' else 'Amazon-Ratings']
        for m in 'QV':
            v=grouped[m,g]
            line.extend(v[k] for k in ('top','O','best'))
        summary.append(line)
    emit('ten',summary)

INK='#19242E'
MUTED='#414D58'
BLUE='#005A80'
RUST='#963C19'
WIDTH=252
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'text.color':INK,'pdf.fonttype':42,
    'svg.fonttype':'none','svg.hashsalt':'top-k-log','axes.unicode_minus':True,'path.simplify':False})
def field(fig,left,bottom,width,height):
    H=fig.get_figheight()*72
    ax=fig.add_axes([left/WIDTH,bottom/H,width/WIDTH,height/H])
    ax.set_xlim(0,width)
    ax.set_ylim(0,height)
    ax.set_axis_off()
    return ax
def label(a,x,y,t,align='center',size=8.4,color=INK,weight='normal',style='normal'):
    a.text(x,y,t,va='center',ha=align,fontsize=size,color=color,weight=weight,style=style)
def make(height):
    return plt.figure(figsize=(WIDTH/72,height/72),dpi=144)
def dot(a,x,y,r,style='o',colour=BLUE,openpt=False):
    a.plot([x],[y],ls='none',marker=style,ms=r,mec=colour,mfc='white' if openpt else colour,
            markeredgewidth=1.15 if openpt else .35,clip_on=False,zorder=3)
def integer_sets(cases):
    gaps.check([1,3])
    fig=make(109)
    ax=field(fig,3,57,246,49)
    bx=field(fig,3,3,246,49)
    for a,letter,caption in [(ax,'a','Seven rows, top two'),(bx,'b','Row 431, top four')]:
        label(a,1,42,letter,'left',9,INK,'bold')
        label(a,16,42,caption,'left',8.8,INK)
    label(ax,245,42,'Constructed','right',8.2,MUTED)
    label(bx,245,42,'Archived','right',8.2,MUTED)
    for v,x in [(1,12),(2,123),(3,234)]:
        dot(ax,x,24,6,colour=RUST if v==2 else BLUE,openpt=(v==2))
        label(ax,x,9,'2 excluded' if v==2 else str(v),color=RUST if v==2 else INK)
    lo,hi=cases[0][1]
    exact=cases[-1][1][0]
    for v in range(lo,hi+1):
        x=12+(v-lo)*222/(hi-lo)
        is_actual=v==exact
        dot(bx,x,24,4.0 if is_actual else 3.0,'D' if is_actual else 'o',RUST if is_actual else BLUE)
        if v in (lo,100,exact,hi):
            label(bx,x,9,str(v),color=RUST if is_actual else INK)
    return fig

def comparison_graph():
    table=distinct.eight()
    distinct.prove(table,4,lambda a:3 if a<=4 else 1)
    w=[]
    for k,j in ((5,1),(6,3),(7,1)):
        i,t=table[k]
        w.append(t[i]-t[j])
    assert w[0]==w[1]+w[2]==-4
    fig=make(116)
    ax=field(fig,0,0,WIDTH,116)
    def arc(start,end,rad=0,query=False):
        arrow=FancyArrowPatch(start,end,connectionstyle='arc3,rad='+str(rad),arrowstyle='-|>',
              mutation_scale=10,shrinkA=11,shrinkB=11,linewidth=1.05,color=RUST if query else BLUE,
              linestyle=(0,(4,2)) if query else '-')
        ax.add_patch(arrow)
    a=(23,68)
    b=(229,68)
    c=(126,18)
    arc(b,a,.27,True)
    arc(a,b)
    arc(a,c)
    arc(c,b)
    for xy,k in ((a,0),(b,1),(c,3)):
        ax.add_patch(plt.Circle(xy,8.8,fill=False,ec=INK,lw=.8))
        label(ax,*xy,str(k),size=9)
    label(ax,126,107,'Query v   +a',color=RUST)
    for (x,y,name),t in zip(((126,77,'D'),(56,26,'F'),(196,26,'G')),w):
        label(ax,x,y,name+'   '+str(t).replace('-','−'),size=8.7)
    return fig

def information(cases):
    fig=make(152)
    ax=field(fig,0,0,WIDTH,152)
    def x(t):
        return 99+(t-79)*3.37
    ax.plot([x(100)]*2,[15,133],lw=.85,color=MUTED,ls=(0,(2.5,2.5)),zorder=1)
    label(ax,x(100),143,'Budget 100',size=8.1,color=MUTED)
    for i,(name,(lo,hi)) in enumerate(cases):
        y=124-19*i-(6 if i>=3 else 0)
        label(ax,2,y,name,'left',8.2,INK)
        if lo==hi:
            dot(ax,x(lo),y,5,'D',RUST)
            label(ax,x(lo)+6,y,str(lo),'left',8.1,RUST)
        else:
            ax.plot([x(lo),x(hi)],[y,y],lw=1.15,color=BLUE,zorder=2)
            for e,off,side in ((lo,-4,'right'),(hi,4,'left')):
                dot(ax,x(e),y,3.7)
                if e==101:
                    label(ax,x(e),y+8.8,str(e),'left',8.1,INK)
                else:
                    label(ax,x(e)+off,y,str(e),side,8.1,INK)
    label(ax,163,6,'Net agreements lost',size=8.2,color=MUTED)
    return fig

def build(out,preflight=None,extra=None):
    box,cases=source_data()
    build_tables(box,out)
    dest=out/'figures'
    dest.mkdir(parents=True,exist_ok=True)
    for name,fn in [('sets',lambda:integer_sets(cases)),('paths',comparison_graph),('lookups',lambda:information(cases))]:
        fig=fn()
        fig.canvas.draw()
        if preflight:
            preflight(fig,name)
        fig.savefig(dest/(name+'.pdf'),metadata=dict(Creator=None,Producer=None,CreationDate=None))
        if extra:
            extra.mkdir(exist_ok=True,parents=True)
            fig.savefig(extra/(name+'.svg'),metadata={'Date':None,'Creator':None})
            fig.savefig(extra/(name+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
        plt.close(fig)
    print('Rebuilt three figures and numerical table bodies.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('--extra',type=Path)
    args=parser.parse_args()
    build(args.destination,extra=args.extra)
