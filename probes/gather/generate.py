import re,subprocess,os,sys,numpy as np
T,root=sys.argv[1:]; rnd=np.random.default_rng(11); L=[]
AXK='''kernel {n}
input table bf16[{t}, {c}]
input index fp32[1, {r}]
output out bf16[{o}, {c}]
segment {{
    order = load index on sdma[0]
{body}
}}
'''
def build(D,src):
    open(D+'/base.axk','w').write(src); subprocess.run([T,'build',D+'/base.axk',D+'/kernel.asm'],check=True); return open(D+'/kernel.asm').read()
def stream(asm,name):
    m=re.search(rf'(?ms)^\.stream {re.escape(name)}, [^\n]*\n(.*?)(?=^\.|\Z)',asm); assert m,name; return m
def put(asm,name,body):
    m=stream(asm,name); return asm[:m.start(1)]+body+asm[m.end(1):]
def one(s,a,b,k=1):
    assert s.count(a)==k,(a,s.count(a)); return s.replace(a,b)
def finish(name,D,asm,table,index,out,note):
    open(D+'/kernel.asm','w').write(asm); os.remove(D+'/base.axk')
    table.astype('<u2').tofile(D+'/in_table.bin'); index.astype('<u4').tofile(D+'/in_index.bin'); out.astype('<u2').tofile(D+'/out_out.bf16.bin')
    subprocess.run([T,'asm',D+'/kernel.asm',D+'/check.axmodel'],check=True); os.remove(D+'/check.axmodel')
    L.append(f'{len(L)+1}\t{name}\t{note}')
def zero4(): return ''.join(f'    ldi count{i}_m1, 0\n' for i in range(4))
def data(t,c,r,dup=True):
    table=(np.arange(t*c,dtype=np.uint32)*40503>>3 & 0x3fff | 0x2000).reshape(t,c)
    table[:,0]=np.arange(t)&0x7fff
    index=rnd.choice(t,r,replace=False)
    if dup: index[1]=index[0]
    return table,index
def dma(name,t,c,r,bit,note):
    D=os.path.join(root,name); os.makedirs(D,exist_ok=True); row=2*c
    asm=build(D,AXK.format(n=name,t=t,c=c,r=r,o=r,body=f'    picked = load table[..{r}, :] on sdma[0]\n    out[:] = store picked on sdma[1]'))
    s=stream(asm,'sdma0.source.0')[1]; i=s.index('    await s7, 2\n'); tail=s[i:]
    ptr=re.search(r'ldm (r\d+)\.\.(r\d+), (\[r0 \+ \w+\])',tail)[3]; off=re.search(r'ldm r\d+, (\[r0 \+ \w+\])',tail)[1]
    asm=put(asm,'sdma0.source.0',s[:i]+'    ldi start, 2\n    wait 0\n')
    idx=re.search(r'ldi address, (\w+)',stream(asm,'sdma0.target.0')[1])[1]
    ib=4*r
    ocm='    await s7, 2\n    ldi line_bytes_m1, 3\n    mv base, r0\n    ldi address, 0\n'+zero4()+f'    ldi write_mode, 0\n    ldi crc, 0\n    ldi start, 1\n    wait 0\n    ldi line_bytes_m1, {ib-1}\n    ldi address, {idx}\n    ldi start, 1\n    wait 0\n'
    k=stream(asm,'sdma0.core.0')[1]; j=k.rindex('    ldi dram_beats_m1')
    k=k[:j]+f'''    ldi flags, 1
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi flags, 0x23
    ldi dram_beats_m1, {r*row//32-1}
    ldi ocm_beats_m1, {ib//32-1}
    ldi out_beats_m1, {r*row//32-1}
    ldi 0x08, {bit<<24|row-1:#x}
    ldm r50..r51, {ptr}
    mv 0x09, r50..r51
    ldm r52, {off}
    mv 0x0b, r52
    ldi 0x0c, 0
    ldi 0x0d, {row}
    ldi 0x0e, {r-1}
    ldi 0x0f, 0
    ldi 0x10, {t-1}
    ldi 0x11, 0
    ldi 0x12, {r-1}
    ldi 0x13, 0
    ldi start, 1
    wait 0
'''
    asm=put(asm,'sdma0.core.0',k)
    g=stream(asm,'sdma0.target.0')[1]; j=g.index('    post s7, 2\n')+len('    post s7, 2\n')
    asm=put(asm,'sdma0.target.0',g[:j]+'    ldi line_bytes_m1, 3\n    ldi address, 0\n    ldi start, 1\n    wait 0\n'+g[j:])
    # The index stream of the unit comes before its core stream.
    m=re.search(r'(?m)^\.stream sdma0\.core\.0',asm); asm=asm[:m.start()]+'.stream sdma0.ocm_source.0, sdma0.ocm_source\n'+ocm+asm[m.start():]
    start=re.search(r'(?m)^    add\.setr (r\d+), r0, line\(sdma0\.core\.0\)\n',asm)
    asm=asm[:start.start()]+f'    add.setr {start[1]}, r0, line(sdma0.ocm_source.0)\n    mv sdma0.fifo1_address, {start[1]}\n    ldi sdma0.fifo1_lines_m1, lines_m1(sdma0.ocm_source.0)\n    ldi sdma0.doorbell, 2\n'+asm[start.start():]
    table,index=data(t,c,r); finish(name,D,asm,table,index,table[index],note)
def scatter(name,t,c,r,note):
    # out has t rows. Rows that no index selects keep their old value.
    D=os.path.join(root,name); os.makedirs(D,exist_ok=True); row=2*c; ib=4*r
    asm=build(D,AXK.format(n=name,t=r,c=c,r=r,o=t,body=f'    rows = load table on sdma[0]\n    out[..{r}, :] = store rows on sdma[1]'))
    idx=re.search(r'ldi address, (\w+)',stream(asm,'sdma0.target.0')[1])[1]
    s=stream(asm,'sdma1.source.0')[1]+f'    await s7, 1\n    ldi line_bytes_m1, {ib-1}\n    mv base_lo, r0..r1\n    ldi address, {idx}\n    ldi target, 0\n    ldi start, 1\n    wait 0\n'
    asm=put(asm,'sdma1.source.0',s)
    g=stream(asm,'sdma1.target.0')[1]; i=g.index('    await s8, 2\n')
    ptr=re.search(r'ldm r\d+\.\.r\d+, (\[r0 \+ \w+\])',g[i:])[1]; off=re.search(r'ldm r\d+, (\[r0 \+ \w+\])',g[i:])[1]
    asm=put(asm,'sdma1.target.0',g[:i]+'    ldi line_bytes_m1, 3\n    ldi address, 0\n    ldi start, 1\n    wait 0\n    ldi target, 0x40\n    ldi start, 2\n    wait 0\n')
    o=stream(asm,'sdma1.ocm_source.0')[1]; o=one(o,re.search(r'    ldi line_bytes_m1, \w+\n    mv base, r0\n    ldi address, \w+\n',o)[0],'    await s8, 2\n    ldi line_bytes_m1, 3\n    mv base, r0\n    ldi address, 0\n')
    a=re.search(r'ldi address, (\w+)',stream(asm,'sdma1.ocm_source.0')[1])[1]
    o+=f'    ldi line_bytes_m1, {r*row-1}\n    ldi address, {a}\n    ldi start, 1\n    wait 0\n'; asm=put(asm,'sdma1.ocm_source.0',o)
    k=stream(asm,'sdma1.core.0')[1]; j=k.index('    ldi flags, 1\n')
    asm=put(asm,'sdma1.core.0',k[:j]+f'''    ldi flags, 1
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi flags, 0x43
    ldi dram_beats_m1, {ib//32-1}
    ldi ocm_beats_m1, {r*row//32-1}
    ldi out_beats_m1, {r*row//32-1}
    ldi 0x08, {row-1}
    ldm r50..r51, {ptr}
    mv 0x09, r50..r51
    ldm r52, {off}
    mv 0x0b, r52
    ldi 0x0c, 0
    ldi 0x0d, {row}
    ldi 0x0e, {r-1}
    ldi 0x0f, 0
    ldi 0x10, 0xffff
    ldi 0x11, 0
    ldi 0x12, {r-1}
    ldi 0x13, 0
    ldi start, 1
    wait 0
''')
    table,index=data(r,c,r,False); index=rnd.choice(t,r,replace=False); out=np.zeros((t,c),np.uint32); out[index]=table; finish(name,D,asm,table,index,out,note)
def vector(name,t,c,r,note):
    D=os.path.join(root,name); os.makedirs(D,exist_ok=True); row=2*c; ib=4*r
    asm=build(D,AXK.format(n=name,t=t,c=c,r=r,o=r,body=f'    all = load table on sdma[1]\n    buffer picked bf16[{r}, {c}]\n    picked[:] = teng.mul(all[..{r}, :], all[..{r}, :]) on teng[0]\n    out[:] = store picked on sdma[1]'))
    idx=re.search(r'ldi address, (\w+)',stream(asm,'sdma0.target.0')[1])[1]
    i0=stream(asm,'teng0.in0.0')[1]; aw=re.findall(r'    await [^\n]*\n',i0); at=re.search(r'ldi address, (\w+)',i0)[1]
    n0=''.join(aw)+f'    await s7, 1\n    ldi line_bytes_m1, 3\n    mv base, r0\n    ldi address, 0\n'+zero4()+f'    ldi write_mode, 0\n    ldi crc, 0\n    ldi start, 1\n    wait 0\n    ldi line_bytes_m1, {ib-1}\n    ldi address, {idx}\n    ldi start, 1\n    wait 0\n'
    asm=put(asm,'teng0.in0.0',n0); asm=put(asm,'teng0.in1.0','    ldi write_mode, 0\n    ldi crc, 0\n    ldi start, 2\n    wait 0\n')
    core='    ldi flags, 0x120\n'+''.join(f'    ldi 0x{x:02x}, 0\n' for x in range(8,0x11))+f'''    ldi in0_beats_m1, 0
    ldi out_beats_m1, 0
    ldi 0x4a, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi flags, 0x560
    ldi in0_beats_m1, {ib//32-1}
    ldi in1_beats_m1, {r*row//32-1}
    ldi out_beats_m1, {r*row//32-1}
    mv 0x40, r0
    ldi 0x41, {at}
    ldi 0x42, {row}
    ldi 0x43, 0
    ldi 0x44, {row-1}
    ldi 0x45, {r-1}
    ldi start, 1
    wait 0
'''
    asm=put(asm,'teng0.core.0',core)
    o=stream(asm,'teng0.output.0')[1]; to=re.search(r'ldi address, (\w+)',o)[1]; post=re.findall(r'    post [^\n]*\n',o); assert len(post)==1
    asm=put(asm,'teng0.output.0','    ldi line_bytes_m1, 3\n    mv base, r0\n    ldi address, 0\n'+''.join(f'    ldi stride{i}, 0\n' for i in range(4))+zero4()+f'    ldi write_mode, 0\n    ldi crc, 0\n    ldi start, 1\n    wait 0\n    ldi line_bytes_m1, {row-1}\n    ldi address, {to}\n    ldi stride0, {row}\n    ldi count0_m1, {r-1}\n    ldi start, 1\n    wait 0\n'+post[0])
    table,index=data(t,c,r); finish(name,D,asm,table,index,table[index],note)
vector('p01_vector_small',64,512,16,'control: the vector unit gathers 16 rows of 1024 bytes from OCM')
vector('p02_vector_kv',1024,576,512,'the vector unit gathers 512 rows of 1152 bytes from OCM')
scatter('p03_scatter_small',64,128,32,'control: SDMA scatters 32 rows of 256 bytes to DRAM. Fill out with 0 before the start')
dma('p04_gather_small',64,128,32,1,'SDMA gathers 32 rows of 256 bytes from DRAM, bit 24 of 0x08 is 1')
dma('p05_gather_small_bit0',64,128,32,0,'the same with bit 24 = 0')
dma('p06_gather_kv',8192,576,512,1,'SDMA gathers 512 rows of 1152 bytes from 8192 rows in DRAM, bit 24 = 1')
dma('p07_gather_kv_bit0',8192,576,512,0,'the same with bit 24 = 0')
open(root+'/MANIFEST.tsv','w').write('order\tprobe\tnote\n'+'\n'.join(L)+'\n')
