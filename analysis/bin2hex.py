# analysis/bin2hex.py SAMPLE.bin IDX[,IDX...] > out.txt   (IDX 0-based); hex MSB first as kitty/ABC
import sys, struct
f=open(sys.argv[1],'rb'); K,cnt=struct.unpack('ii',f.read(8)); nw=1<<(K-6)
for i in map(int,sys.argv[2].split(',')):
    f.seek(8+i*nw*8); w=struct.unpack(f'{nw}Q',f.read(nw*8))
    print(''.join(f'{x:016x}' for x in reversed(w)))
