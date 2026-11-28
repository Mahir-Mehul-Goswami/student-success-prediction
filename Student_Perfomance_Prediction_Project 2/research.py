"""Reproducible stage-specific study-status classification. No GUI dependencies."""
from pathlib import Path
import hashlib, io, json, platform, sys, time, zipfile, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from threadpoolctl import threadpool_limits
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    precision_recall_curve, average_precision_score, roc_curve, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CLASSES = np.array(['Dropout', 'Enrolled', 'Graduate'])
ENROL = ['Marital status','Application mode','Application order','Course',
 'Daytime/evening attendance','Previous qualification','Previous qualification (grade)',
 'Nacionality',"Mother's qualification","Father's qualification","Mother's occupation",
 "Father's occupation",'Admission grade','Displaced','Educational special needs',
 'Gender','Age at enrollment','International']
SEM1 = [f'Curricular units 1st sem ({s})' for s in
 ['credited','enrolled','evaluations','approved','grade','without evaluations']]
SEM2 = [c.replace('1st', '2nd') for c in SEM1]
UNCERTAIN = ['Debtor','Tuition fees up to date','Scholarship holder','Unemployment rate','Inflation rate','GDP']
CATEGORICAL = [c for c in ENROL if c not in ['Application order','Previous qualification (grade)', 'Admission grade','Age at enrollment']]
STAGES = {'Enrolment': ENROL, 'First semester': ENROL + SEM1}
COLORS = ['#ee7b86','#8876da','#24aa9a']
plt.rcParams.update({'figure.facecolor':'#f6f8fc','axes.facecolor':'white',
 'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
 'axes.labelcolor':'#334155','text.color':'#172b4d','font.size':10,'savefig.bbox':'tight'})

def slug(s):
    return s.lower().replace(' ', '_').replace('/', '_')

def load_data(path):
    """Read a ZIP member without extracting paths. Reject ambiguous schemas."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Upload the dataset ZIP to {path}. DEMO_MODE must be explicitly enabled for synthetic data.')
    raw = path.read_bytes()
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            members = [n for n in z.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX')]
            candidates = []
            for n in members:
                info = z.getinfo(n)
                if info.file_size > 50_000_000: raise ValueError('CSV exceeds 50 MB limit.')
                d = pd.read_csv(z.open(n), sep=None, engine='python', encoding='utf-8-sig')
                d.columns = d.columns.str.strip()
                if 'Target' in d: candidates.append((n,d))
            if len(candidates) != 1: raise ValueError('ZIP must contain exactly one CSV with a Target column.')
            member, df = candidates[0]
    else:
        df = pd.read_csv(io.BytesIO(raw), sep=None, engine='python', encoding='utf-8-sig'); df.columns = df.columns.str.strip(); member=path.name
    return validate_data(df), {'source':'UPLOADED_DATA', 'source_file':path.name,
        'raw_rows':len(df),'exact_duplicate_rows':int(df.duplicated().sum()),'csv_member':member,'sha256':hashlib.sha256(raw).hexdigest(),
        'reference_dataset':'UCI 697; schema compatibility does not authenticate provenance'}

def validate_data(df):
    df = df.copy(); df.columns = df.columns.str.strip()
    if df.columns.duplicated().any(): raise ValueError('Duplicate column names after whitespace cleaning.')
    required = ENROL + SEM1 + ['Target']
    missing = sorted(set(required) - set(df.columns))
    if missing: raise ValueError(f'Missing required columns: {missing}')
    if df.Target.isna().any(): raise ValueError('Target contains missing labels.')
    df['Target'] = df.Target.astype(str).str.strip()
    if set(df.Target) != set(CLASSES): raise ValueError(f'Target must contain exactly {CLASSES.tolist()}')
    for c in df.columns.drop('Target'):
        df[c] = pd.to_numeric(df[c], errors='raise')
    df = df.replace([np.inf,-np.inf],np.nan)
    if df[required[:-1]].isna().all().any(): raise ValueError('A required feature is entirely missing.')
    # Exact duplicate records must not cross development and test partitions.
    df = df.drop_duplicates().reset_index(drop=True)
    if df.Target.value_counts().min() < 20: raise ValueError('At least 20 records per class required.')
    return df

def synthetic_data(n=900):
    """Schema-compatible artificial data for software testing; never research evidence."""
    r=np.random.default_rng(SEED); d={}
    domains={'Marital status':[1,2,4],'Application mode':[1,17,39,43],'Course':[33,171,9119,9500],
        'Previous qualification':[1,2,19], 'Nacionality':[1,41,26],
        "Mother's qualification":[1,3,19],"Father's qualification":[1,3,19],
        "Mother's occupation":[0,4,9],"Father's occupation":[0,4,9]}
    for c in CATEGORICAL: d[c]=r.choice(domains.get(c,[0,1]),n)
    d.update({'Application order':r.integers(0,7,n),'Previous qualification (grade)':r.uniform(95,190,n),
        'Admission grade':r.uniform(95,190,n),'Age at enrollment':r.integers(17,58,n)})
    for sem,cols in [(1,SEM1),(2,SEM2)]:
        enrolled=r.integers(4,10,n); approved=np.array([r.integers(0,x+1) for x in enrolled])
        for c,vals in zip(cols,[r.integers(0,3,n),enrolled,enrolled+r.integers(0,9,n),approved,
            np.where(approved>0,r.uniform(10,19,n),0),np.minimum(enrolled-approved,r.integers(0,3,n))]): d[c]=vals
    for c in UNCERTAIN: d[c]=r.integers(0,2,n) if c in UNCERTAIN[:3] else r.normal(1,2,n)
    latent=0.025*(d['Admission grade']-130)+0.55*(d[SEM1[3]]-3)+r.normal(0,1.4,n)
    d['Target']=np.where(latent < -0.5,'Dropout',np.where(latent < 1.4,'Enrolled','Graduate'))
    return validate_data(pd.DataFrame(d)), {'source':'SYNTHETIC_DEMO_ONLY','seed':SEED,'rows_generated':n}

def preprocess(features):
    cats=[c for c in features if c in CATEGORICAL]; nums=[c for c in features if c not in cats]
    return ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
            ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats)],remainder='drop')

def pipeline(features, estimator):
    return Pipeline([('preprocess',preprocess(features)),('model',estimator)])

def probabilities(model, X):
    p=model.predict_proba(X)
    return p[:,[list(model.classes_).index(c) for c in CLASSES]]

def metrics(y,p):
    pred=CLASSES[np.argmax(p,axis=1)]; yd=np.asarray(y)=='Dropout'; pd_=pred=='Dropout'
    onehot=(np.asarray(y)[:,None]==CLASSES[None,:]).astype(float)
    return {'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=CLASSES,average='macro',zero_division=0),
      'balanced_accuracy':balanced_accuracy_score(y,pred),'dropout_precision':precision_score(yd,pd_,zero_division=0),
      'dropout_recall':recall_score(yd,pd_,zero_division=0),'log_loss':log_loss(y,p,labels=CLASSES),
      'multiclass_brier':np.mean(np.sum((p-onehot)**2,axis=1)),
      'dropout_average_precision':average_precision_score(yd,p[:,0]),'dropout_roc_auc':roc_auc_score(yd,p[:,0])}

def wilson(k,n):
    if n==0:return (np.nan,np.nan)
    z=1.95996398454; ph=k/n; den=1+z*z/n; mid=(ph+z*z/(2*n))/den
    half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return mid-half,mid+half

def group_errors(X,y,p,stage,model_name):
    truth=np.asarray(y)=='Dropout'; pred=CLASSES[p.argmax(1)]=='Dropout'; rows=[]
    groups={'Gender code':X['Gender'].astype(str),
        'Age band':pd.Series(np.where(X['Age at enrollment']<25,'Under 25','25 and older'),index=X.index),
        'International code':X['International'].astype(str)}
    for attribute,values in groups.items():
        for g in sorted(values.unique()):
            mask=(values==g).to_numpy(); pos=int((mask&truth).sum()); neg=int((mask&~truth).sum())
            fn=int((mask&truth&~pred).sum()); fp=int((mask&~truth&pred).sum()); n=int(mask.sum())
            row={'stage':stage,'model':model_name,'attribute':attribute,'group':g,'n':n,
                'actual_dropouts':pos,'actual_other':neg,'FN':fn,'FP':fp}
            for name,k,den in [('FNR',fn,pos),('FPR',fp,neg)]:
                ok=n>=30 and den>=10; lo,hi=wilson(k,den) if ok else (np.nan,np.nan)
                row.update({name:k/den if ok else np.nan,f'{name}_lower':lo,f'{name}_upper':hi,
                  f'{name}_status':'reported' if ok else 'suppressed: n<30 or denominator<10'})
            rows.append(row)
    return rows

def reliability_table(y,p,stage,name,bins=10):
    rows=[]; y=np.asarray(y)
    for j,c in enumerate(CLASSES):
        ids=np.minimum((p[:,j]*bins).astype(int),bins-1)
        for b in range(bins):
            mask=ids==b; n=int(mask.sum()); k=int((y[mask]==c).sum()); lo,hi=wilson(k,n)
            rows.append({'stage':stage,'model':name,'class':c,'bin':b,'count':n,
                'mean_probability':p[mask,j].mean() if n else np.nan,
                'observed_fraction':k/n if n else np.nan,'lower':lo,'upper':hi})
    return rows

def bootstrap(y,pa,pb=None,repeats=1000):
    """Class-stratified test bootstrap; paired indices for stage differences."""
    y=np.asarray(y); r=np.random.default_rng(SEED); groups=[np.flatnonzero(y==c) for c in CLASSES]
    keys=['macro_f1','balanced_accuracy','dropout_recall','log_loss','multiclass_brier']
    def quick(yy,pp):
        pr=CLASSES[pp.argmax(1)]
        cm=confusion_matrix(yy,pr,labels=CLASSES); tp=cm.diagonal(); counts=cm.sum(1); pc=cm.sum(0)
        f=np.divide(2*tp,counts+pc,out=np.zeros(3,dtype=float),where=(counts+pc)>0)
        ll=-np.log(np.clip(pp[np.arange(len(yy)),np.searchsorted(CLASSES,yy)],1e-15,1)).mean()
        return np.array([f.mean(),np.mean(tp/counts),tp[0]/counts[0],ll,
          np.mean(np.sum((pp-(yy[:,None]==CLASSES))**2,axis=1))])
    vals=[]
    for _ in range(repeats):
        ix=np.concatenate([r.choice(g,len(g),replace=True) for g in groups]); v=quick(y[ix],pa[ix])
        if pb is not None:v=quick(y[ix],pb[ix])-v
        vals.append(v)
    observed=quick(y,pa) if pb is None else quick(y,pb)-quick(y,pa)
    lo,hi=np.percentile(vals,[2.5,97.5],axis=0)
    return [{'metric':k,'estimate':float(o),'lower':float(l),'upper':float(h),'bootstrap_repeats':repeats,
        'interpretation':'first semester minus enrolment' if pb is not None else 'held-out estimate'}
        for k,o,l,h in zip(keys,observed,lo,hi)]

def save_plot(fig,out,name,source):
    fig.text(.01,.005,source,fontsize=7,color='#64748b'); fig.tight_layout(rect=[0,.025,1,1])
    fig.savefig(out/'figures'/f'{name}.png',dpi=160); plt.close(fig)

def audit(df,out,source):
    out=Path(out); (out/'tables').mkdir(parents=True,exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    df.describe().T.to_csv(out/'tables/descriptive_statistics.csv')
    pd.DataFrame({'missing':df.isna().sum(),'dtype':df.dtypes.astype(str),'unique_values':df.nunique()}).to_csv(out/'tables/schema.csv')
    counts=df.Target.value_counts().reindex(CLASSES); counts.rename('count').to_csv(out/'tables/class_distribution.csv')
    rows=[]
    for c in df.columns.drop('Target'):
        timing='enrolment' if c in ENROL else 'first semester' if c in SEM1 else 'excluded'
        reason='Static entry variable; verify availability locally' if c in ENROL else 'First semester assessment' if c in SEM1 else 'Second semester leakage' if c in SEM2 else 'Unverified snapshot timing or unknown field'
        rows.append({'feature':c,'timing':timing,'reason':reason,'encoding':'categorical' if c in CATEGORICAL else 'numeric','primary_model_included':c in ENROL+SEM1})
    pd.DataFrame(rows).to_csv(out/'tables/feature_timing_audit.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar(CLASSES,counts,color=COLORS);ax.set(title='Recorded study outcomes',ylabel='Students')
    for i,n in enumerate(counts): ax.text(i,n,str(n),ha='center',va='bottom')
    save_plot(fig,out,'01_outcome_distribution',source)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,c in zip(axs,['Age at enrollment','Admission grade']):
        for cl,color in zip(CLASSES,COLORS):ax.hist(df.loc[df.Target==cl,c],bins=20,alpha=.45,label=cl,color=color)
        ax.set(title=c,ylabel='Students');ax.legend(fontsize=8)
    save_plot(fig,out,'02_entry_distributions',source)
    fig,ax=plt.subplots(figsize=(7,4)); vals=[df.loc[df.Target==c,SEM1[3]].dropna() for c in CLASSES]
    ax.boxplot(vals,tick_labels=CLASSES);ax.set(title='First semester achievement by recorded outcome',ylabel='Approved curricular units')
    save_plot(fig,out,'03_semester_achievement',source)
    numeric=['Age at enrollment','Admission grade','Previous qualification (grade)']+SEM1
    corr=df[numeric].corr(); fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='BrBG')
    labels=[c.replace('Curricular units 1st sem','S1') for c in numeric]
    ax.set_xticks(range(len(labels)),labels,rotation=80,ha='right');ax.set_yticks(range(len(labels)),labels);fig.colorbar(im,ax=ax,shrink=.6);ax.set_title('Numeric feature correlation — descriptive only')
    save_plot(fig,out,'04_numeric_correlation',source)
    fig,ax=plt.subplots(figsize=(9,4)); df.isna().sum().sort_values(ascending=False).head(15).plot.barh(ax=ax,color='#8876da');ax.set(title='Missing value audit',xlabel='Missing observations')
    save_plot(fig,out,'05_missingness',source)

@threadpool_limits.wrap(limits=1, user_api='blas')
def run_experiment(df,provenance,output='outputs/research',fast=False,bootstrap_repeats=1000):
    """fast reduces grid/trees/bootstraps for tests; never silently used for final research."""
    started=time.time(); out=Path(output); audit(df,out,provenance['source'])
    (out/'models').mkdir(exist_ok=True)
    ids=np.arange(len(df)); train,test=train_test_split(ids,test_size=.2,random_state=SEED,stratify=df.Target)
    ytr=df.Target.iloc[train]; yt=df.Target.iloc[test]; Xtest=df.iloc[test]
    split=pd.DataFrame({'row_id':ids,'partition':np.where(np.isin(ids,test),'test','train')})
    split.to_csv(out/'tables/split_membership.csv',index=False)
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    results=[]; reports=[]; cvs=[]; bins=[]; groups=[]; predrows=[]; confidence=[]; selected={}; bundles={}; importances=[]
    all_probs={}; trees=40 if fast else 200
    for stage,features in STAGES.items():
        print(f'\n{stage}: {len(features)} permitted predictors',flush=True)
        Xtr=df.iloc[train][features]; Xte=df.iloc[test][features]
        candidates={
            'Majority baseline':(DummyClassifier(strategy='most_frequent'),{}),
            'Logistic regression':(LogisticRegression(max_iter=3000,solver='lbfgs',random_state=SEED),
                {'model__C':[1.] if fast else [.1,1.,10.], 'model__class_weight':[None] if fast else [None,'balanced']}),
            'Random forest':(RandomForestClassifier(n_estimators=trees,random_state=SEED,n_jobs=1),
                {'model__max_depth':[None] if fast else [None,12], 'model__min_samples_leaf':[2] if fast else [1,5],
                'model__class_weight':[None] if fast else [None,'balanced']})}
        fitted={}; stage_cv={}
        for name,(est,grid) in candidates.items():
            search=GridSearchCV(pipeline(features,est),grid,cv=cv,scoring='f1_macro',n_jobs=1,refit=True,error_score='raise',return_train_score=False)
            search.fit(Xtr,ytr); fitted[name]=search.best_estimator_;stage_cv[name]=search.best_score_
            for i,par in enumerate(search.cv_results_['params']):
                cvs.append({'stage':stage,'model':name,'parameters':json.dumps(par),'mean_cv_macro_f1':search.cv_results_['mean_test_score'][i],
                  'std_cv_macro_f1':search.cv_results_['std_test_score'][i], 'selected_parameters':par==search.best_params_})
            print(f'  {name}: CV macro F1 {search.best_score_:.4f}',flush=True)
        # All algorithm/hyperparameter decisions use development CV only.
        winner=max(stage_cv,key=stage_cv.get);selected[stage]=winner
        cal=CalibratedClassifierCV(clone(fitted[winner]),method='sigmoid',cv=StratifiedKFold(3,shuffle=True,random_state=SEED),ensemble=True)
        cal.fit(Xtr,ytr); fitted['Calibrated CV winner']=cal
        for name,model in fitted.items():
            p=probabilities(model,Xte); all_probs[(stage,name)]=p; m=metrics(yt,p)
            results.append({'stage':stage,'model':name,'primary_cv_selected':name==winner,'cv_macro_f1':stage_cv.get(name,np.nan),**m})
            pr=CLASSES[p.argmax(1)]; report=classification_report(yt,pr,labels=CLASSES,output_dict=True,zero_division=0)
            for cl in CLASSES:reports.append({'stage':stage,'model':name,'class':cl,**report[cl]})
            for row_id,true,guess,pp in zip(test,yt,pr,p):predrows.append({'row_id':int(row_id),'stage':stage,'model':name,'actual':true,'predicted':guess,**dict(zip(CLASSES,pp))})
            bins.extend(reliability_table(yt,p,stage,name));groups.extend(group_errors(Xtest,yt,p,stage,name))
            for ci in bootstrap(yt,p,repeats=bootstrap_repeats):confidence.append({'stage':stage,'model':name,**ci})
            if name in [winner,'Calibrated CV winner']:
                fig,ax=plt.subplots(figsize=(5,4)); cm=confusion_matrix(yt,pr,labels=CLASSES); ax.imshow(cm,cmap='Purples')
                for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else '#172b4d')
                ax.set_xticks(range(3),CLASSES);ax.set_yticks(range(3),CLASSES);ax.set(xlabel='Predicted',ylabel='Actual',title=f'{stage} · {name}')
                save_plot(fig,out,f'confusion_{slug(stage)}_{slug(name)}',provenance['source'])
        # Held-out permutation importance is descriptive, never fed back into model selection.
        imp=permutation_importance(fitted[winner],Xte,yt,scoring='f1_macro',n_repeats=3 if fast else 10,random_state=SEED,n_jobs=1)
        fi=pd.DataFrame({'feature':features,'importance':imp.importances_mean,'std':imp.importances_std}).sort_values('importance',ascending=False)
        fi['stage']=stage;fi['model']=winner;importances.extend(fi.to_dict('records'))
        fig,ax=plt.subplots(figsize=(9,6)); top=fi.head(12).iloc[::-1];ax.barh(top.feature.str.replace('Curricular units 1st sem','S1',regex=False),top.importance,xerr=top['std'],color='#24aa9a')
        ax.set(title=f'{stage} · permutation importance',xlabel='Decrease in held-out macro F1 (association only)');save_plot(fig,out,f'importance_{slug(stage)}',provenance['source'])
        bundle={'stage':stage,'features':features,'model':fitted[winner],'calibrated_model':cal,'model_name':winner,
          'reference':df.iloc[train][features].copy(),'classes':CLASSES.tolist(),'source':provenance['source'],
          'seed':SEED,'sklearn_version':sklearn_version,'decision_rule':'three-class argmax; threshold tool separate'}
        bundles[stage]=bundle; joblib.dump(bundle,out/'models'/f'{slug(stage)}.joblib')
    delta=[]
    for name in ['Majority baseline','Logistic regression','Random forest','Calibrated CV winner','CV-selected primary']:
        a=selected['Enrolment'] if name=='CV-selected primary' else name;b=selected['First semester'] if name=='CV-selected primary' else name
        for ci in bootstrap(yt,all_probs[('Enrolment',a)],all_probs[('First semester',b)],bootstrap_repeats):delta.append({'comparison':name,**ci})
    tables={'model_comparison':results,'class_metrics':reports,'cross_validation':cvs,'reliability_bins':bins,
        'subgroup_errors':groups,'test_predictions':predrows,'bootstrap_intervals':confidence,
        'paired_stage_differences':delta,'permutation_importance':importances}
    for n,rows in tables.items():pd.DataFrame(rows).to_csv(out/'tables'/f'{n}.csv',index=False)
    comparison=pd.DataFrame(results)
    fig,ax=plt.subplots(figsize=(10,5));pivot=comparison.pivot(index='model',columns='stage',values='macro_f1');pivot.plot.barh(ax=ax,color=['#8876da','#24aa9a']);ax.set(xlim=(0,1),xlabel='Held-out macro F1',title='Model and prediction-stage comparison');save_plot(fig,out,'06_model_comparison',provenance['source'])
    bt=pd.DataFrame(bins)
    for stage in STAGES:
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for j,(ax,cl) in enumerate(zip(axes,CLASSES)):
            ax.plot([0,1],[0,1],'--',color='#94a3b8')
            for name,color in [(selected[stage],'#8876da'),('Calibrated CV winner','#24aa9a')]:
                t=bt[(bt.stage==stage)&(bt.model==name)&(bt['class']==cl)&(bt['count']>0)]
                ax.plot(t.mean_probability,t.observed_fraction,'o-',label=name,color=color,markersize=4)
            ax.set(title=cl,xlabel='Mean predicted probability',ylabel='Observed fraction',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=6)
        fig.suptitle(f'{stage} · classwise reliability (bin counts in CSV)');save_plot(fig,out,f'calibration_{slug(stage)}',provenance['source'])
    fig,axes=plt.subplots(1,2,figsize=(11,4)); yd=np.asarray(yt)=='Dropout'
    for stage,color in [('Enrolment','#8876da'),('First semester','#24aa9a')]:
        p=all_probs[(stage,selected[stage])][:,0];prec,rec,_=precision_recall_curve(yd,p);fpr,tpr,_=roc_curve(yd,p)
        axes[0].plot(rec,prec,color=color,label=stage);axes[1].plot(fpr,tpr,color=color,label=stage)
    axes[0].axhline(yd.mean(),ls='--',color='#94a3b8');axes[1].plot([0,1],[0,1],'--',color='#94a3b8')
    axes[0].set(title='Dropout vs other · precision recall',xlabel='Recall',ylabel='Precision');axes[1].set(title='Dropout vs other · ROC',xlabel='False positive rate',ylabel='True positive rate')
    for ax in axes:ax.legend()
    save_plot(fig,out,'07_dropout_discrimination',provenance['source'])
    gt=pd.DataFrame(groups);fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric in zip(axes,['FNR','FPR']):
        for i,stage in enumerate(STAGES):
            t=gt[(gt.stage==stage)&(gt.model==selected[stage])&(gt.attribute=='Gender code')].dropna(subset=[metric])
            x=np.arange(len(t))+i*.17;ax.errorbar(x,t[metric],yerr=[t[metric]-t[metric+'_lower'],t[metric+'_upper']-t[metric]],fmt='o',label=stage,capsize=4)
            ax.set_xticks(np.arange(len(t))+.085,t.group)
        ax.set(title=f'Gender code · dropout {metric}',xlabel='Recorded code',ylabel=metric,ylim=(0,1));ax.legend(fontsize=8)
    save_plot(fig,out,'08_subgroup_errors',provenance['source'])
    dd=pd.DataFrame(delta);t=dd[(dd.comparison=='CV-selected primary') & dd.metric.isin(['macro_f1','balanced_accuracy','dropout_recall'])]
    fig,ax=plt.subplots(figsize=(8,4));ax.errorbar(t.estimate,np.arange(len(t)),xerr=[t.estimate-t.lower,t.upper-t.estimate],fmt='o',color='#8876da',capsize=5);ax.axvline(0,ls='--',color='#94a3b8');ax.set_yticks(np.arange(len(t)),t.metric);ax.set(title='Paired stage differences · 95% bootstrap intervals',xlabel='First semester minus enrolment');save_plot(fig,out,'09_paired_stage_differences',provenance['source'])
    metadata={**provenance,'seed':SEED,'rows_after_deduplication':len(df),'train_n':len(train),'test_n':len(test),
        'test_class_counts':yt.value_counts().to_dict(),'selected_models':selected,'fast_test_mode':fast,
        'bootstrap_repeats':bootstrap_repeats,'bootstrap_method':'class-stratified paired test resampling, conditional on fitted models and fixed class counts',
        'python':sys.version,'sklearn':sklearn_version,'pandas':pd.__version__,'numpy':np.__version__,
        'run_seconds':round(time.time()-started,2),'stages':STAGES,'excluded_uncertain_fields':UNCERTAIN,
        'limits':['One Portuguese institution; no temporal/external validation','First semester is retrospective; withdrawal dates unavailable',
          'Financial and economic snapshots excluded due to uncertain prediction-time availability',
          'No causal interpretation, intervention effectiveness or participant usability claims',
          'Group errors are descriptive; sparse rates suppressed; no fairness certification',
          'Primary models selected using training CV; calibration is prespecified secondary analysis']}
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    summary=['# Results generated by this execution',f"\nSource: **{provenance['source']}**. Train n={len(train)}, test n={len(test)}.",
      '\nPrimary models were selected by five-fold development macro F1. Calibration is secondary.']
    for stage in STAGES:
        row=comparison[(comparison.stage==stage)&comparison.primary_cv_selected].iloc[0]
        summary.append(f"\n- {stage}: {row['model']}; test macro F1 {row.macro_f1:.4f}; balanced accuracy {row.balanced_accuracy:.4f}; dropout recall {row.dropout_recall:.4f}; log loss {row.log_loss:.4f}.")
    summary += ['\nUse paired_stage_differences.csv for intervals. Brier uses sum over three classes (range 0–2).',
        '\nThese are benchmark results, not proof of impact on retention. If source is SYNTHETIC_DEMO_ONLY, none are dissertation findings.',
        '\nSee run_metadata.json for complete limitations and reproducibility details.']
    (out/'RESULTS_SUMMARY.md').write_text('\n'.join(summary))
    print(f'\nCompleted: {out.resolve()} in {time.time()-started:.1f}s',flush=True)
    return {'output':str(out.resolve()),'comparison':comparison,'bundles':bundles,'metadata':metadata}

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='/content/predict+students+dropout+and+academic+success.zip');ap.add_argument('--output',default='outputs/research');ap.add_argument('--demo',action='store_true');ap.add_argument('--fast',action='store_true');ap.add_argument('--bootstrap',type=int,default=1000);a=ap.parse_args()
    data,prov=synthetic_data() if a.demo else load_data(a.data)
    run_experiment(data,prov,a.output,a.fast,a.bootstrap)
