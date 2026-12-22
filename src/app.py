import json
from pathlib import Path
from threading import Lock
import streamlit as st
from src.ingestion import documents,chunks,Index
from src.ranking import Evidence
from src.graph import StudyGraph
from src.agents import LocalLLM,Profile
st.set_page_config(page_title='StudyGraph',page_icon='📚',layout='wide')
st.markdown("""<style>.block-container{max-width:1180px;padding-top:2.4rem}[data-testid="stSidebar"]{background:#e8f4f2}h1,h2,h3{letter-spacing:-.03em}</style>""",unsafe_allow_html=True)
@st.cache_resource
def embed():
 from src.semantic import encoder
 return encoder(),Lock()
@st.cache_resource
def model(generative):
 if generative:
  from src.advanced import GenerativeLLM,Verifier
  return GenerativeLLM(),Verifier(),Lock()
 return LocalLLM(),None,Lock()
if 'profile' not in st.session_state:st.session_state.profile=Profile(Path('profiles/default.json'))
profile=st.session_state.profile
with st.sidebar:
 st.header('Материалы курса')
 files=st.file_uploader('PDF, TXT, MD',accept_multiple_files=True,type=['pdf','txt','md'])
 if len({f.name for f in files})!=len(files):st.error('Имена файлов должны быть уникальны');st.stop()
 data={f.name:f.getvalue() for f in files} or documents()
 if not files:st.caption('Математический анализ и аналитическая геометрия · 31 семинар')
 variant=st.selectbox('Выбор цитат',['Автономный режим','Улучшенный выбор + Qwen','Исходный Qwen'])
 offline=variant=='Автономный режим'
 neural=False if offline else st.checkbox('MiniLM + TF-IDF',True)
 limit=st.slider('Максимум поисков',1,3,3)
 gen=variant=='Исходный Qwen' and st.checkbox('Свободная генерация + NLI (пилот)',disabled=not (Path('model15.gguf').is_file() and Path('verifier/full.onnx').is_file()))
 try:
  if st.session_state.get('index_key')!=(data,neural):
   with st.spinner('Индексация материалов…'):
    e,lock=embed() if neural else (None,Lock())
    with lock:st.session_state.idx=Index(chunks(data),e)
    st.session_state.index_key=(data,neural)
  idx=st.session_state.idx
 except Exception as e:st.error(str(e));st.stop()
 st.caption(f'{len(data)} документов · {len(idx.docs)} фрагментов')
 st.caption('Модель работает локально.')
 st.subheader('Профиль')
 st.write(profile.tip())
 if st.button('Очистить профиль'):
  profile.data={'history':[],'review':{}};profile.save();st.rerun()
st.title('StudyGraph')
st.caption('Пять агентов · поиск с источниками · память студента')
tab,et,mt=st.tabs(['Вопрос к материалам','Эксперимент','Память'])
with tab:
 mode=st.radio('Режим',['Сравнить','Baseline','Multi-Agent'],horizontal=True,label_visibility='collapsed')
 with st.form('question'):
  q=st.text_input('Вопрос',value='Что такое первообразная функции; как определяется вторая производная?' if not files else '')
  go=st.form_submit_button('Найти ответ',type='primary')
 if go and q.strip():
  try:
   with st.spinner('Агенты обрабатывают запрос…'):
    if offline:llm,verifier,lock=Evidence(idx),None,Lock()
    else:
     llm,verifier,lock=model(gen)
     if variant=='Улучшенный выбор + Qwen':llm=Evidence(idx,llm)
    pipe=StudyGraph(idx,llm,profile,limit,verifier)
    with lock:
     if neural:
      _,elock=embed()
      with elock:runs={m:pipe.run(q,m=='Multi-Agent') for m in (['Baseline','Multi-Agent'] if mode=='Сравнить' else [mode])}
     else:runs={m:pipe.run(q,m=='Multi-Agent') for m in (['Baseline','Multi-Agent'] if mode=='Сравнить' else [mode])}
    st.session_state.runs=runs;st.session_state.run_key=(st.session_state.index_key,variant,gen,limit)
  except Exception as e:st.error(str(e))
 if st.session_state.get('run_key')==(st.session_state.index_key,variant,gen,limit):
  runs=st.session_state.get('runs',{})
  for col,(label,r) in zip(st.columns(len(runs)),runs.items()) if runs else []:
   with col:
    st.subheader(label)
    st.caption(f"{len(r['trace'])} поисков · {r['calls']} LLM · {r['ms']/1000:.2f} с")
    if not r['claims']:st.info(r['answer'])
    for j,c in enumerate(r['claims']):
     name,pg,n=c['source'].rsplit(':',2)
     with st.container(border=True):
      st.write(c['text']);st.caption(f'{name} · стр. {pg} · фрагмент {n}')
      if c['text']!=idx.docs[c['source']]:st.write(idx.docs[c['source']])
      st.download_button('Открыть файл источника',data[name],file_name=name,key=f'{label}{j}')
      if label=='Multi-Agent' and st.button('Повторить эту тему позже',key=f'review{j}'):
       profile.feedback(name);st.success('Тема добавлена')
    with st.expander('Ход работы агентов'):
     st.write('Planner',r['plan'])
     for t in r['trace']:st.text(t['query']);st.caption(', '.join(t['hits']))
     st.write('Critic',r['critique'] or 'Не используется')
     st.write('Memory',r['memory_context'] or 'Не используется')
with et:
 st.subheader('Целевые показатели (ещё не измерены)')
 goals=Path('eval/targets.json')
 if goals.is_file():
  target=json.loads(goals.read_text(encoding='utf8'))
  st.table([{'Метрика':k,'Цель':('≥'+str(round(v['min']*100))+'%') if 'min' in v else ('≤'+str(round(v['max']*100))+'%')} for k,v in target.items() if isinstance(v,dict)])
 result_file=st.selectbox('Сохранённый эксперимент',['offline_results','results','full_results'])
 p=Path('eval')/(result_file+'.json')
 if p.exists():
  d=json.loads(p.read_text());group=st.selectbox('Категория',['all','single','multi','absent'])
  st.table([{'Метрика':k,**{m:round(v[group][k],4) if isinstance(v[group][k],float) else v[group][k] for m,v in d.items()}} for k in next(iter(d.values()))[group]])
  st.download_button('Журнал эксперимента',p.with_suffix('.jsonl').read_bytes(),file_name=p.with_suffix('.jsonl').name)
 else:st.info('Повторный эксперимент: python -m eval.improved')
with mt:
 st.write(profile.tip())
 st.write('История последних запросов')
 for row in reversed(profile.data['history'][-10:]):st.write(row['question'],row['topics'] or 'Нет подтверждений')
