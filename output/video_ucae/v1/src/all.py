import subprocess,sys
P=[subprocess.Popen([sys.executable,'render.py',str(i),'5'],stdout=open(f'seg/{i}.log','w'),stderr=subprocess.STDOUT,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS) for i in range(5)]
print([p.wait() for p in P])
