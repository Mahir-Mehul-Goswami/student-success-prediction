"""Luma: educator-facing Gradio prototype. Load only model files you created."""
from pathlib import Path
import html, json, tempfile, zipfile
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import gradio as gr
from research import CLASSES, CATEGORICAL, STAGES, SEM1, slug

CSS='''
.gradio-container {max-width:1400px!important;background:#f5f7fc!important;color:#172b4d!important;font-family:Inter,ui-sans-serif,system-ui,sans-serif!important}
#hero {padding:34px 38px;border-radius:26px;background:linear-gradient(115deg,#272456 0%,#575397 55%,#218b91 100%);color:white;margin:14px 0 22px;box-shadow:0 14px 38px #26315b18}
#hero .eyebrow {letter-spacing:.2em;text-transform:uppercase;font-size:11px;color:#d7d5ff;font-weight:700}
#hero h1 {font-size:40px!important;line-height:1.15;margin:12px 0;color:white!important;letter-spacing:-1.2px}
#hero p {max-width:740px;color:#e8eafb!important;font-size:15px;line-height:1.7}
.pills {display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.pills span {padding:6px 12px;border:1px solid #ffffff38;border-radius:40px;font-size:11px;color:#eafaff}
.kpis {display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:10px 0 22px}.kpi {background:white;border:1px solid #e5e9f3;border-radius:18px;padding:20px;box-shadow:0 4px 15px #2b315306}
.kpi small {color:#76819a;font-size:11px;text-transform:uppercase;letter-spacing:.08em}.kpi strong {display:block;font-size:28px;color:#37385f;line-height:1.7}.kpi em {color:#718096;font-size:11px;font-style:normal}
.notice {border:1px solid #d7dbee;border-radius:14px;padding:14px 18px;background:#eef0fc;color:#424c70;font-size:13px;line-height:1.6;margin:12px 0}
.result {padding:22px 26px;border-radius:20px;background:linear-gradient(120deg,#eeebfb,#e6f7f3);border:1px solid #d7e4ed;color:#223653}.result h2{font-size:26px;color:#34355c!important;margin:8px 0}.result p{color:#425473!important}
.tab-nav {gap:6px;padding:10px 0!important}.tab-nav button {border-radius:10px!important;font-weight:600!important}
button.primary {background:linear-gradient(95deg,#7464c5,#348f98)!important;border:none!important;box-shadow:0 5px 16px #7464c526!important}
footer {display:none!important}
@media(max-width:750px){.kpis{grid-template-columns:repeat(2,1fr)}#hero{padding:25px}#hero h1{font-size:30px!important}}
'''
THEME=gr.themes.Soft(primary_hue='violet',secondary_hue='teal',neutral_hue='slate',radius_size='lg')

def card(label,value,detail):
    return f'<div class="kpi"><small>{html.escape(label)}</small><strong>{html.escape(str(value))}</strong><em>{html.escape(detail)}</em></div>'

class Dashboard:
    def __init__(self,output):
        self.root=Path(output).resolve();self.meta=json.loads((self.root/'run_metadata.json').read_text())
        # joblib is pickle based: never accept arbitrary uploaded model files.
        self.bundles={s:joblib.load(self.root/'models'/f'{slug(s)}.joblib') for s in STAGES}
        self.comparison=pd.read_csv(self.root/'tables/model_comparison.csv')
        self.preds=pd.read_csv(self.root/'tables/test_predictions.csv')
        self.archive=self.root/'dissertation_results.zip'
        with zipfile.ZipFile(self.archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.root.rglob('*')):
                if p.is_file() and p!=self.archive:z.write(p,p.relative_to(self.root))

    def template(self,stage,profile='Sample A'):
        ref=self.bundles[stage]['reference']; idx={'Sample A':0,'Sample B':min(10,len(ref)-1),'Sample C':min(25,len(ref)-1)}[profile]
        # Exact observed training profiles avoid inventing inconsistent educational records.
        return pd.DataFrame({'Feature':ref.columns,'Value':ref.iloc[idx].values})

    def validate_input(self,df,stage):
        b=self.bundles[stage];features=b['features']
        missing=sorted(set(features)-set(df.columns))
        if missing:raise ValueError('Missing predictors: '+', '.join(missing))
        if not len(df):raise ValueError('No student records supplied.')
        if len(df)>5000:raise ValueError('Batch limit is 5,000 rows.')
        x=df.loc[:,features].copy()
        for c in features:
            x[c]=pd.to_numeric(x[c],errors='raise')
            if not np.isfinite(x[c].to_numpy(dtype=float)).all():raise ValueError(f'{c}: supply a finite numeric value for every record.')
            ref=b['reference'][c].dropna()
            if c in CATEGORICAL:
                bad=~x[c].isin(ref.unique())
                if bad.any():raise ValueError(f'{c}: unsupported category. Allowed codes: {sorted(ref.unique().tolist())}')
            elif ((x[c]<ref.min())|(x[c]>ref.max())).any():
                raise ValueError(f'{c}: outside training range [{ref.min():g}, {ref.max():g}]. Prototype rejects extrapolation.')
            if ('Curricular units' in c and '(grade)' not in c) or c in ['Application order','Age at enrollment']:
                if not np.equal(x[c],np.floor(x[c])).all():raise ValueError(f'{c}: integer values required.')
        if stage=='First semester':
            if (x[SEM1[3]]>x[SEM1[1]]).any():raise ValueError('Approved units cannot exceed enrolled units.')
            if (x[SEM1[5]]>x[SEM1[1]]).any():raise ValueError('Units without evaluations cannot exceed enrolled units.')
        return x

    def predict_frame(self,df,stage,variant):
        x=self.validate_input(df,stage);b=self.bundles[stage]
        m=b['calibrated_model'] if variant=='Calibrated secondary' else b['model']
        p=m.predict_proba(x);p=p[:,[list(m.classes_).index(c) for c in CLASSES]]
        return pd.DataFrame({'Predicted status':CLASSES[p.argmax(1)],**{f'P({c})':p[:,j] for j,c in enumerate(CLASSES)},
           'Prediction stage':stage,'Model variant':variant,'Data source':self.meta['source']})

    def single(self,stage,variant,table):
        try:
            t=pd.DataFrame(table)
            if t.shape[1]!=2:raise ValueError('Input table must have Feature and Value columns.')
            t.columns=['Feature','Value']
            if t.Feature.duplicated().any() or set(t.Feature)!=set(STAGES[stage]):raise ValueError('Keep exactly the feature names for the selected stage. Reload a sample to reset.')
            df=pd.DataFrame([dict(zip(t.Feature,t.Value))]);result=self.predict_frame(df,stage,variant);row=result.iloc[0]
            probs=[float(row[f'P({c})']) for c in CLASSES]
            fig=go.Figure(go.Bar(x=probs,y=CLASSES,orientation='h',marker_color=['#ee7b86','#8876da','#24aa9a'],text=[f'{p:.1%}' for p in probs],textposition='outside'))
            fig.update_layout(template='plotly_white',height=300,xaxis={'range':[0,1.12],'tickformat':'.0%','title':'Estimated probability'},yaxis={'autorange':'reversed'},margin={'l':40,'r':45,'t':20,'b':40},paper_bgcolor='#ffffff',font={'color':'#334155'})
            label=html.escape(row['Predicted status']);source=html.escape(self.meta['source'])
            msg=f'<div class="result"><small>{html.escape(stage)} · {html.escape(variant)} · {source}</small><h2>Most likely recorded outcome: {label}</h2><p>Estimated dropout probability: <b>{probs[0]:.1%}</b>. This is an uncertain pattern-based estimate, not a diagnosis or a causal explanation. Review all three probabilities.</p></div>'
            return msg,fig,result
        except (ValueError,TypeError,KeyError) as e:raise gr.Error(str(e))

    def batch(self,file,stage,variant):
        try:
            if file is None:raise ValueError('Upload a CSV first.')
            if Path(file).stat().st_size>10_000_000:raise ValueError('CSV limit is 10 MB.')
            df=pd.read_csv(file,sep=None,engine='python',encoding='utf-8-sig');df.columns=df.columns.str.strip()
            if df.columns.duplicated().any():raise ValueError('Duplicate input column names.')
            result=self.predict_frame(df,stage,variant);result.insert(0,'Input row',np.arange(1,len(result)+1))
            folder=Path(tempfile.mkdtemp(prefix='student_predictions_'));target=folder/'predictions.csv';result.to_csv(target,index=False)
            extra=sorted(set(df.columns)-set(STAGES[stage]));msg=f'{len(result)} records processed. Only the {len(STAGES[stage])} permitted stage predictors were used. Ignored {len(extra)} extra columns, including labels or later-stage fields if present. Row numbers refer to uploaded CSV order.'
            return result.head(100),str(target),msg
        except (ValueError,TypeError,KeyError,pd.errors.ParserError) as e:raise gr.Error(str(e))

    def threshold(self,stage,threshold):
        name=self.meta['selected_models'][stage];d=self.preds[(self.preds.stage==stage)&(self.preds.model==name)]
        truth=d.actual.eq('Dropout').to_numpy();pred=d.Dropout.to_numpy()>=threshold
        tp=int((truth&pred).sum());fn=int((truth&~pred).sum());fp=int((~truth&pred).sum());tn=int((~truth&~pred).sum())
        metrics=pd.DataFrame([{'Threshold':threshold,'Alerts':int(pred.sum()),'Alert fraction':pred.mean(),'TP':tp,'FN':fn,'FP':fp,'TN':tn,
            'Dropout precision':tp/(tp+fp) if tp+fp else np.nan,'Dropout recall':tp/(tp+fn),'FPR':fp/(fp+tn)}])
        return metrics

    def example_file(self,stage):
        path=self.root/f'{slug(stage)}_batch_template.csv'
        self.bundles[stage]['reference'].head(3).to_csv(path,index=False)
        return str(path)

    def build(self):
        m=self.meta; source=m['source'];synthetic=source=='SYNTHETIC_DEMO_ONLY'
        with gr.Blocks(theme=THEME,css=CSS,title='Luma | Student Success Research',analytics_enabled=False) as demo:
            gr.HTML('<div id="hero"><div class="eyebrow">Luma / Learning analytics research</div><h1>Student success, in perspective.</h1><p>Explore study-status predictions, compare information windows, and inspect the evidence behind each estimate.</p><div class="pills"><span>Enrolment + first semester</span><span>Three outcome classes</span><span>Human review required</span></div></div>')
            gr.HTML(f'<div class="notice"><b>{html.escape(source)}</b> · '+('Synthetic data and dummy baseline are for software demonstration only. Do not report these scores as dissertation findings.' if synthetic else 'Public benchmark prototype. Results describe this dataset and split; no live student decisions or retention-effect claims.')+'</div>')
            gr.HTML('<div class="kpis">'+card('Records',f"{m['rows_after_deduplication']:,}",'after duplicate removal')+card('Development',f"{m['train_n']:,}",'five-fold stratified CV')+card('Held-out test',f"{m['test_n']:,}",'shared across both stages')+card('Prediction windows','2','18 entry / 24 semester predictors')+'</div>')
            with gr.Tabs():
                with gr.Tab('01 · Overview'):
                    gr.Markdown('### A controlled comparison\nAcademic performance means **eventual recorded study status**: Dropout, Enrolled or Graduate. Enrolled is the recorded observation endpoint, not a final lifetime outcome. The same 80/20 split is used for both windows. Model selection uses training cross-validation only.')
                    gr.Dataframe(self.comparison.round(4),interactive=False,label='Held-out comparison — primary_cv_selected identifies the CV-selected model')
                    gr.Image(str(self.root/'figures/06_model_comparison.png'),show_label=False)
                    gr.Markdown('The six uncertain financial and economic snapshot fields and all second-semester fields are excluded. Static entry fields still require local timing verification before reuse.')
                with gr.Tab('02 · Try a scenario'):
                    gr.Markdown('### Inspect a complete student profile\nSamples are public training profiles for interface testing. Edit **Value** only, using the original UCI codes. All predictors are supplied explicitly; there are no hidden student defaults. Numeric values outside training ranges and unseen categories are rejected.')
                    with gr.Row():
                        stage=gr.Radio(list(STAGES),value='Enrolment',label='Prediction window')
                        variant=gr.Radio(['Primary CV winner','Calibrated secondary'],value='Primary CV winner',label='Probability model')
                        profile=gr.Dropdown(['Sample A','Sample B','Sample C'],value='Sample A',label='Load a training sample')
                    inputs=gr.Dataframe(value=self.template('Enrolment'),headers=['Feature','Value'],datatype=['str','number'],interactive=True,type='pandas',label='Editable predictor values',col_count=(2,'fixed'))
                    stage.change(self.template,[stage,profile],inputs);profile.change(self.template,[stage,profile],inputs)
                    predict=gr.Button('Estimate recorded study status',variant='primary')
                    result_html=gr.HTML('<div class="notice">Choose a window, review the complete profile, then estimate.</div>')
                    chart=gr.Plot(label='Class probability distribution');record=gr.Dataframe(interactive=False,label='Prediction output')
                    predict.click(self.single,[stage,variant,inputs],[result_html,chart,record],api_name='predict_student')
                    gr.Markdown('Estimated probabilities are model outputs. Calibration is assessed at population level and does not guarantee an individual outcome. No interventions or punitive recommendations are generated.')
                with gr.Tab('03 · Batch testing'):
                    gr.Markdown('### Score a CSV\nUse a template or the original CSV. Only predictors allowed at the selected window are used; Target and later variables are ignored. No names or identifiers are needed. The downloaded file contains only input row numbers and prediction results.')
                    with gr.Row():
                        bst=gr.Radio(list(STAGES),value='Enrolment',label='Batch window')
                        bv=gr.Radio(['Primary CV winner','Calibrated secondary'],value='Primary CV winner',label='Batch variant')
                    template=gr.File(value=self.example_file('Enrolment'),label='Download example CSV');bst.change(self.example_file,bst,template)
                    upload=gr.File(file_types=['.csv'],type='filepath',label='Upload test CSV')
                    go_batch=gr.Button('Run batch predictions',variant='primary');preview=gr.Dataframe(interactive=False,label='Preview — first 100 rows');download=gr.File(label='Download complete predictions');status=gr.Textbox(label='Validation summary',interactive=False)
                    go_batch.click(self.batch,[upload,bst,bv],[preview,download,status],api_name='predict_batch')
                with gr.Tab('04 · Research evidence'):
                    gr.Markdown('### Evidence ready for dissertation analysis\nFigures and tables are computed by the pipeline. Test-set permutation importance measures predictive association, not causation. Paired bootstrap intervals condition on fitted models and fixed class counts; they do not include model-development or institution-shift uncertainty.')
                    table_names=['class_metrics','cross_validation','bootstrap_intervals','paired_stage_differences','permutation_importance','feature_timing_audit','descriptive_statistics']
                    choose_table=gr.Dropdown(table_names,value='paired_stage_differences',label='Results table')
                    table=gr.Dataframe(pd.read_csv(self.root/'tables/paired_stage_differences.csv').round(4),interactive=False)
                    choose_table.change(lambda name:pd.read_csv(self.root/'tables'/f'{name}.csv').round(4),choose_table,table)
                    figs=sorted((self.root/'figures').glob('*.png'));choose_fig=gr.Dropdown([p.name for p in figs],value=figs[0].name,label='Figure')
                    plot=gr.Image(str(figs[0]),show_label=False);choose_fig.change(lambda name:str(self.root/'figures'/name),choose_fig,plot)
                    gr.File(str(self.archive),label='Download figures, CSV tables, models and run metadata')
                with gr.Tab('05 · Calibration and group errors'):
                    gr.Markdown('### Probability reliability and descriptive error audit\nEach reliability bin includes a count and Wilson interval for its observed frequency. FNR means missed eventual dropouts; FPR means false dropout alerts among other outcomes. Group rates are suppressed when n < 30 or the relevant denominator < 10. Codes retain the source definitions. This audit does not certify fairness.')
                    gr.Dataframe(pd.read_csv(self.root/'tables/subgroup_errors.csv').round(4),interactive=False,label='Subgroup counts, rates and Wilson 95% intervals')
                    gr.Dataframe(pd.read_csv(self.root/'tables/reliability_bins.csv').round(4),interactive=False,label='Classwise probability bins')
                    gr.Markdown('### Exploratory threshold sandbox\nThis binary dropout alert tool is separate from three-class argmax evaluation. Moving this slider inspects the held-out labels; it must not be used to tune a threshold and then claim independent test performance. Any deployment threshold needs a separate validation population and an agreed support policy.')
                    thstage=gr.Radio(list(STAGES),value='Enrolment',label='Sandbox window');th=gr.Slider(.05,.95,value=.5,step=.05,label='Dropout alert threshold')
                    thtable=gr.Dataframe(self.threshold('Enrolment',.5).round(4),interactive=False)
                    th.change(self.threshold,[thstage,th],thtable);thstage.change(self.threshold,[thstage,th],thtable)
                with gr.Tab('06 · Study notes'):
                    gr.Markdown('''### What this prototype establishes
It evaluates a quantitative secondary-data benchmark and a technical software artefact. It does not establish causal explanations, institutional transfer, participant usability or improved retention.

### Software and dissertation alignment
The implementation uses **Gradio**, replacing the Streamlit mentioned in Chapter 1. Record that change in the methodology. Report the fixed feature-timing exclusions and exact run configuration. Do not use synthetic-mode findings as empirical evidence.

### Privacy and model handling
Use de-identified public or synthetic records only. Public share links expose the running prototype to anyone with the link. Batch files are written to the runtime's temporary directory and disappear when the runtime is reset. Never upload or load untrusted joblib models.

### Decision support
A predicted status is uncertain. Sensitive demographics and proxies can contribute to group disparities. Review error counts, uncertainty and context; a human must retain responsibility. No support intervention has been tested here.
''')
                    gr.JSON(m,label='Reproducibility record')
            gr.Markdown('Luma · MSc dissertation research prototype · Public benchmark evidence · No automated student decisions')
        return demo

def build_app(output='outputs/research'):
    return Dashboard(output).build()

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='outputs/research');ap.add_argument('--share',action='store_true');a=ap.parse_args()
    build_app(a.output).queue().launch(share=a.share,show_error=True)
