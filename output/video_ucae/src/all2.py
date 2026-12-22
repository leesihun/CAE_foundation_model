import subprocess,sys
P=[subprocess.Popen([sys.executable,'render2.py',str(i),'9'],stdout=open(f'seg2/{i}.log','w'),stderr=subprocess.STDOUT,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS) for i in range(9)]
print([p.wait() for p in P])

open('seg2/list.txt','w').write(''.join(f"file '{i}.mp4'\n" for i in range(9)))
