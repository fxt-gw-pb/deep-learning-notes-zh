import fitz,os
B='/Users/fpb/Obsidian_Vault/self-learning/DeepLearning/'
for f,name,off,a,z in [('Bishop-Bishop_深度学习-基础与概念_中译本.pdf','Bishop',30,31,558),('Prince_理解深度学习_中译本.pdf','Prince',23,24,467)]:
    d=fitz.open(B+'教材/'+f); od=B+f'_tmp_agy/pages/{name}'; os.makedirs(od,exist_ok=True)
    for p in range(a,z+1):
        d[p-1].get_pixmap(dpi=115,colorspace=fitz.csGRAY).save(f'{od}/p{p-off:03d}.png')
