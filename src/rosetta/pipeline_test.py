engfile=open("dataset/small_vocab_en.txt",'r',encoding="utf-8")
frfile=open("dataset/small_vocab_fr.txt",'r',encoding="utf-8")

dataen=engfile.read().replace("\n", "")
datafr=frfile.read().replace("\n", "")

dataen=dataen.split('.')
datafr=datafr.split('.')

dataen = [p + '.' for p in dataen if p]
datafr = [p + '.' for p in datafr if p]

dataen = [p.replace('\' ','\'') for p in dataen if p]
datafr = [p.replace('\' ','\'') for p in datafr if p]

dataen = [p.replace(' .','').replace('.','') for p in dataen if p]
datafr = [p.replace(' .','').replace('.','') for p in datafr if p]

dataen = [p.replace(',','').replace(' ,','').replace('  ',' ') for p in dataen if p]
datafr = [p.replace(',','').replace(' ,','').replace('  ',' ') for p in datafr if p]

for T in dataen :
    print(T)