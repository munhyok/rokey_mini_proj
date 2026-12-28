"""index.src.html -> index.html (사진 내장) + 대본.md (슬라이드 안의 대본 + qna.md)"""
import base64,re,html
s=open('index.src.html',encoding='utf-8').read()
b=base64.b64encode(open('hero.jpg','rb').read()).decode()
open('index.html','w',encoding='utf-8').write(s.replace('href="hero.jpg"',f'href="data:image/jpeg;base64,{b}"'))
tx=lambda t:html.unescape(re.sub('<[^>]+>','',re.sub(r'</?b>','**',t))).strip()
main=[];app=[];tot=core=0
for i,x in enumerate(re.findall(r'<section.*?</section>',re.sub(r'<script>.*?</script>','',s,flags=re.S),re.S),1):
    t=tx(re.search(r'<h[12]>(.*?)</h[12]>',x,re.S)[1])
    m,k,n=re.search(r'<aside class="note" data-min="([^"]+)"( data-core)?>(.*?)</aside>',x,re.S).groups()
    ps=[tx(p) for p in re.findall(r'<p>(.*?)</p>',n,re.S)];body='\n\n'.join(ps)
    if m=='부록': app.append(f'## {i}. {t}\n\n{body}');continue
    a,c=map(int,m.split(':'));q=a*60+c;tot+=q;core+=q if k else 0;L=sum(map(len,ps))
    main.append(f'## {i}. {t} ({m}{", 핵심" if k else ""})\n\n{body}');print(i,m,L,round(L/q*60),'자/분')
head=f'''# RC카 추적 로봇 발표 대본

본 발표 {len(main)}장, {tot//60}분 {tot%60:02d}초입니다. '핵심' 표시 {sum(", 핵심" in x for x in main)}장에 {core//60}분 {core%60:02d}초를 씁니다. 굵은 글씨는 천천히 강조할 문장입니다.

조작: 좌우 화살표나 스페이스로 넘기고, `S` 키로 화면에 대본을 띄웁니다. 대본 창은 청중 화면에도 보이므로 연습할 때만 쓰세요.

시간이 밀리면 2번과 6번을 한 문장으로 줄이세요. 핵심 슬라이드는 줄이지 마세요.

'''
open('대본.md','w',encoding='utf-8').write(head+'\n\n'.join(main)+'\n\n# 부록 (질문이 나올 때만)\n\n발표하지 않습니다. 변수나 제어식 질문이 나오면 해당 슬라이드로 넘겨 설명합니다. 대괄호 안은 읽지 않고 행동으로 옮깁니다.\n\n'+'\n\n'.join(app)+'\n\n'+open('qna.md',encoding='utf-8').read())
print(tot,core,sum(1 for _ in app))
