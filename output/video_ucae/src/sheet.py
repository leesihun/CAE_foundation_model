from PIL import Image
import sys
out,*names=sys.argv[1:]
im=[Image.open(f'still/{n.replace(":","_")}.png').convert('RGB').resize((960,540)) for n in names]
W=Image.new('RGB',(2*970,-(-len(im)//2)*550),'#888')
for i,m in enumerate(im): W.paste(m,((i%2)*970,(i//2)*550))
W.save(f'still/{out}.png')
