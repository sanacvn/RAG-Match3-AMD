def flow(steps):
    return '<div class="flow">' + '<i>&#8595;</i>'.join(f'<div class="box"><b>{a}</b><span>{b}</span></div>' for a,b in steps) + '</div>'
def li(items): return '<ul>' + ''.join(f'<li>{x}</li>' for x in items) + '</ul>'
def stats(x): return '<div class="stats">' + ''.join(f'<div><b>{n}</b><span>{l}</span></div>' for n,l in x) + '</div>'
def table(t, head, rows): return f'<h3>{t}</h3><table><tr><th>{head[0]}</th><th>{head[1]}</th></tr>' + ''.join(f'<tr><td>{a}</td><td>{b}</td></tr>' for a,b in rows) + '</table>'
def page(title, meta, link, problem, built, steps, points, head, results, nums=(), extra=''):
    return f'''<section><h2>{title}</h2><p class="meta">{meta}<br>{link}</p>{stats(nums)}
<div class="cols"><div><h3>Problem</h3><p>{problem}</p><h3>What I built</h3><p>{built}</p>
<h3>Engineering decisions</h3>{li(points)}<h3>{head}</h3>{li(results)}</div>
<div><h3>Architecture</h3>{flow(steps)}</div></div>{extra}</section>'''
def a(u): return f'<a href="https://{u}">{u}</a>'

css='''@page{size:A4;margin:14mm}*{box-sizing:border-box;margin:0;padding:0}
body{font:10.2pt/1.45 Helvetica,Arial,sans-serif;color:#1b1f27}
section{break-after:page}section:last-of-type{break-after:auto}
header{border-bottom:2px solid #1d4ed8;padding-bottom:9px;margin-bottom:16px}
h1{font-size:21pt;line-height:1.2}h2{font-size:15pt;color:#1d4ed8;margin-bottom:3px}
h3{font-size:8.8pt;text-transform:uppercase;letter-spacing:.06em;color:#475569;margin:13px 0 4px}
a{color:#1d4ed8;text-decoration:none}.meta{color:#475569;font-size:9pt}
.cols{display:grid;grid-template-columns:1.45fr 1fr;gap:20px}
ul{padding-left:14px}li{margin-bottom:4px}
.flow{display:flex;flex-direction:column;align-items:stretch}
.box{border:1px solid #93a8d8;border-radius:6px;background:#f3f6fd;padding:4px 9px;text-align:center}
.box b{display:block;font-size:9.5pt}.box span{display:block;font-size:8.3pt;color:#475569}
i{font-style:normal;text-align:center;color:#1d4ed8;line-height:1.35}
.stats{display:flex;gap:10px;margin-top:10px}.stats div{flex:1;background:#1d4ed8;color:#fff;border-radius:7px;padding:9px 11px}
.stats b{display:block;font-size:17pt;line-height:1.2}.stats span{font-size:8.3pt}
table{width:100%;border-collapse:collapse;font-size:9pt}th,td{text-align:left;vertical-align:top;padding:5px 8px;border-bottom:1px solid #d7deee}
th{background:#f3f6fd;font-size:8.5pt;color:#475569}td:first-child{width:36%;font-weight:bold}
pre{background:#111827;color:#e5e7eb;border-radius:7px;padding:9px 11px;font:8.6pt/1.5 Menlo,monospace;white-space:pre-wrap}
img{display:block;border-radius:7px;width:54%;margin:0 auto}'''

head=f'''<header><h1>Alia Atikah Sana</h1><p>AI Engineer Intern candidate &middot; Project portfolio</p>
<p class="meta">Computer Science, Brawijaya University &middot; aliaatikah12@gmail.com &middot; {a("github.com/sanacvn")}</p></header>'''

p1=page('Hybrid-Search Document QA (RAG)','Independent project &middot; Oct &ndash; Dec 2026 &middot; Python, PyTorch, Qdrant, OpenRouter',
 a('github.com/sanacvn/RAG-Match3-AMD'),
 'Answering questions over a mixed document collection is only useful if each answer can be traced back to its source.',
 'A RAG pipeline for PDF, DOCX, spreadsheets, CSV, text, code and images that returns answers with verifiable citations.',
 [('Documents','PDF, DOCX, XLSX, CSV, images'),('Parse and chunk','page, sheet and line provenance'),('Index in Qdrant','BGE-M3 dense + BM25 sparse'),('Hybrid retrieval','Reciprocal Rank Fusion'),('Generation','Claude Haiku 5.5 or local model'),('Evidence validation','quotes and citations checked'),('Answer + citations','empty when there is no evidence')],
 ['Dense and sparse retrieval are combined to cover both meaning and exact keywords.','Answers without supporting evidence are refused instead of guessed.','A persistent worker keeps models and indexes loaded between queries.','Cloud and local/offline profiles are supported.'],
 'Evaluation',['90% (18/20) correct answers with correct citations on a synthetic holdout set not used for tuning.','Correct source in the top 6 chunks for all 19 answerable questions.','Dense-only scored 85% and BM25-only 90%: on this small set, hybrid did not beat BM25.','37 automated tests cover parsing, retrieval, citation validation and worker lifecycle.'],[('90%','answer and citation accuracy, 20 synthetic questions'),('37','automated tests'),('7','input types: PDF, DOCX, XLSX, CSV, text, code, images')],table('Design details',('Concern','How it is handled'),[('Traceability','Each chunk keeps its file path and page, sheet, row or line.'),('Mixed inputs','Images go to a vision model; code is read but never executed.'),('Bad or huge files','Per-file parse timeout, maximum file size, symlinks skipped.')])+'<h3>Next steps</h3>'+li(['Evaluate on real documents, then publish a live demo.']))

p2=page('Personal AI Agent','Independent project &middot; May 2026 &ndash; present &middot; Python, LangChain, Gemini API, ChromaDB',
 a('github.com/sanacvn/AI_Agent'),
 'Notes, calendar events, documents and tasks live in separate apps.',
 'A Telegram assistant where Gemini selects tools to search notes, manage calendar events, read documents and send reminders.',
 [('Telegram','chat interface'),('Gemini + LangChain','function calling'),('Tool selection','Obsidian RAG (ChromaDB), Calendar, Docs, Notion, web'),('Reply or action','confirmation before new events')],
 ['Calendar, task and document data are fetched in parallel for live context.','Task lists are rendered by the application, separate from LLM-written text, to avoid duplicates.','Scheduled jobs handle reminders and a morning briefing.'],
 'Results',['Accuracy from 72% to 98% on a 124-case test suite, plus 72 regression tests.','Event time accuracy from 40% to 100% (10/10) after fixing a timezone bug.','Note retrieval top-1 from 50% to 75% (15/20) with multilingual embeddings.'],[('72&rarr;98%','accuracy on 124 test cases'),('72','regression tests'),('4','scheduled automations')],table('Scheduled automations',('Job','Behaviour'),[('Contextual reminder','Sends a Calendar event reminder with related context; one fallback alert if there is no reply in 10 minutes.'),('Task nagging','Reminds about tasks due within 3 hours, at most 3 times per task.'),('Morning briefing','Daily at 06:00 from Calendar, to-dos and Notion.'),('Chain reminder','Follows up shortly after matching events end.')])+table('Problems found and fixed',('Problem','Fix'),[('Wrong event times','Corrected timezone handling.'),('Duplicated task lists','Application renders lists; the LLM writes only the conversation.'),('Weak note retrieval','Switched to multilingual embeddings.')])+'<h3>Next steps</h3>'+li(['Move to an always-on server, with persistent memory, authentication and rate limiting.']))

x3='<style>section:last-of-type td,section:last-of-type th{padding:3px 8px}</style><h3>Team demo (interface in Indonesian)</h3><img src="pet_demo.png" style="width:27%">'+table('Validation accuracy, 47 photos',('Model','Correct'),[('DINOv2, preprocessed (team)','45 / 47 (96%)'),('MobileNetV3, preprocessed (team)','43 / 47 (92%)'),('DINOv2, raw (team)','39 / 47 (83%)'),('MobileNetV3, raw (team)','37 / 47 (79%)'),('SVM, handcrafted features (mine)','36 / 47 (77%)'),('XGBoost, handcrafted features (mine)','26 / 47 (55%)')])

p3=page('PET Bottle Quality Inspection','Team project, course final project (Digital Image Processing and Computer Vision) &middot; Oct &ndash; Dec 2026',
 a('github.com/sanacvn/pet-bottle-quality-control')+' &middot; Demo: '+a('pet-bottle-quality-control.vercel.app'),
 'Classify one photo of an Aquviva 700 ml bottle as normal, dented, tilted label or missing label, despite reflections, camera angle and lighting.',
 '<b>My role:</b> handcrafted features and classical ML (SVM, XGBoost); data collection and image preprocessing, shared with a teammate.',
 [('One bottle photo','self-collected at Brawijaya University'),('Find the bottle','blue cap as anchor, then edges'),('Align and crop','body axis, 512 px height'),('63 features','body shape, label angle, texture'),('SVM / XGBoost','classical baseline'),('Predicted class','one of four conditions')],
 ['Imputation, scaling and reference profiles are fitted on training data only.','162 classical ML configurations were compared, selected on macro-F1.','The same preprocessing feeds the deep learning comparison (raw vs preprocessed).'],
 'What we learned',['Preprocessing raised DINOv2 from 39 to 45 correct photos out of 47.','An early label detector found 0 of 15 labels; cap-based ROI and axis alignment raised it to 14 of 15.','Limitation: the split is per photo, so one physical bottle can appear in both training and validation.'],
 [('96%','best model, using our preprocessing'),('77%','my SVM baseline'),('162','ML configurations compared')],x3)

open('portfolio.html','w').write(f'<!doctype html><meta charset="utf-8"><title>Alia Atikah Sana - Portfolio</title><style>{css}</style>'+p1.replace('<section>','<section>'+head,1)+p2+p3)
