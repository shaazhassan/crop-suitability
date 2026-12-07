"""Train a small tabular crop-yield ranker with a strict temporal holdout."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyRegressor

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed/crop_yield_model_dataset.csv'
MODEL_DIR=ROOT/'models'; REPORTS=ROOT/'reports'
CATEGORICAL=['district','season','crop']
TARGET='yield_t_ha'
FORBIDDEN={'yield_t_ha','area_ha','production_t','year'}

def metrics(y,p,unit='t_ha'):
    return {f'mae_{unit}':float(mean_absolute_error(y,p)),
      f'rmse_{unit}':float(np.sqrt(mean_squared_error(y,p))),
      'r2':float(r2_score(y,p)) if len(y)>1 else None}

def main():
    df=pd.read_csv(DATA)
    feature_cols=[c for c in df.columns if c not in FORBIDDEN and c not in ['district','season','crop']]
    numeric=[c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical=CATEGORICAL
    xcols=categorical+numeric
    df=df.sort_values('year').reset_index(drop=True)
    cutoff=int(df.year.max())-2
    train=df[df.year<cutoff].copy(); test=df[df.year>=cutoff].copy()
    if train.empty or test.empty: raise RuntimeError(f'Need temporal train and test data; cutoff={cutoff}')
    crop_baselines=train.groupby(['season','crop'])[TARGET].median().to_dict()
    def relative_scores(frame, column):
        return frame.apply(lambda r:r[column]/crop_baselines[(r['season'],r['crop'])]
          if (r['season'],r['crop']) in crop_baselines and crop_baselines[(r['season'],r['crop'])]>0 else np.nan,axis=1)
    def make_pipeline():
        prep=ColumnTransformer([
          ('numeric',SimpleImputer(strategy='median',add_indicator=True),numeric),
          ('categorical',OneHotEncoder(handle_unknown='ignore'),categorical),
        ],remainder='drop')
        reg=ExtraTreesRegressor(n_estimators=500,min_samples_leaf=3,max_features=0.9,
          random_state=42,n_jobs=-1)
        return Pipeline([('features',prep),('model',reg)])
    model=make_pipeline()
    model.fit(train[xcols],train[TARGET])
    test['prediction_t_ha']=model.predict(test[xcols])
    test['actual_relative_index']=relative_scores(test,TARGET)
    test['raw_model_relative_index']=relative_scores(test,'prediction_t_ha')
    train_relative=relative_scores(train,TARGET)
    relative_model=make_pipeline()
    relative_model.fit(train[xcols],train_relative)
    test['predicted_relative_index']=np.clip(relative_model.predict(test[xcols]),0,None)
    hist_base=test['history_yield_mean_3y']
    baseline_mask=hist_base.notna()
    baseline=metrics(test.loc[baseline_mask,TARGET],hist_base[baseline_mask]) if baseline_mask.any() else None
    dummy=DummyRegressor(strategy='median').fit(train[['year']],train[TARGET])
    median_metrics=metrics(test[TARGET],dummy.predict(test[['year']]))
    model_metrics=metrics(test[TARGET],test.prediction_t_ha)
    relative_metrics=metrics(test.actual_relative_index,test.predicted_relative_index,'index')
    relative_median_metrics=metrics(test.actual_relative_index,np.ones(len(test)),'index')
    # Yield winner ranking: compare crops actually recorded in each held-out district-season.
    groups=[]
    for key,g in test.groupby(['district','year','season']):
        if len(g)<2: continue
        actual_winner=g.loc[g[TARGET].idxmax(),'crop']
        pred_order=g.sort_values('prediction_t_ha',ascending=False).crop.tolist()
        base_order=g.sort_values('history_yield_mean_3y',ascending=False,na_position='last').crop.tolist()
        relative=g.dropna(subset=['actual_relative_index','predicted_relative_index'])
        actual_relative=(relative.loc[relative.actual_relative_index.idxmax(),'crop'] if len(relative) else None)
        relative_order=relative.sort_values('predicted_relative_index',ascending=False).crop.tolist()
        raw_relative_order=relative.sort_values('raw_model_relative_index',ascending=False).crop.tolist()
        history_rel=relative.assign(history_relative_index=relative.history_yield_mean_3y/relative.apply(lambda r:crop_baselines.get((r['season'],r['crop']),np.nan),axis=1)).dropna(subset=['history_relative_index'])
        history_rel_order=history_rel.sort_values('history_relative_index',ascending=False).crop.tolist()
        groups.append({'district':key[0],'year':int(key[1]),'season':key[2],
          'crops_observed':len(g),'actual_best_crop':actual_winner,'predicted_best_crop':pred_order[0],
          'top1_hit':pred_order[0]==actual_winner,'top3_hit':actual_winner in pred_order[:3],
          'history_top1_hit':bool(base_order and base_order[0]==actual_winner),
          'actual_best_relative_crop':actual_relative,'predicted_best_relative_crop':relative_order[0] if relative_order else None,
          'relative_top1_hit':bool(relative_order and relative_order[0]==actual_relative),
          'relative_top3_hit':bool(actual_relative is not None and actual_relative in relative_order[:3]),
          'raw_model_relative_top1_hit':bool(raw_relative_order and raw_relative_order[0]==actual_relative),
          'raw_model_relative_top3_hit':bool(actual_relative is not None and actual_relative in raw_relative_order[:3]),
          'history_relative_top1_hit':bool(history_rel_order and history_rel_order[0]==actual_relative),
          'history_relative_top3_hit':bool(actual_relative is not None and actual_relative in history_rel_order[:3])})
    top1=float(np.mean([g['top1_hit'] for g in groups])) if groups else None
    top3=float(np.mean([g['top3_hit'] for g in groups])) if groups else None
    hist_top1=float(np.mean([g['history_top1_hit'] for g in groups])) if groups else None
    relative_groups=[g for g in groups if g['actual_best_relative_crop'] is not None]
    relative_top1=float(np.mean([g['relative_top1_hit'] for g in relative_groups])) if relative_groups else None
    relative_top3=float(np.mean([g['relative_top3_hit'] for g in relative_groups])) if relative_groups else None
    raw_relative_top1=float(np.mean([g['raw_model_relative_top1_hit'] for g in relative_groups])) if relative_groups else None
    raw_relative_top3=float(np.mean([g['raw_model_relative_top3_hit'] for g in relative_groups])) if relative_groups else None
    history_relative_top1=float(np.mean([g['history_relative_top1_hit'] for g in relative_groups])) if relative_groups else None
    history_relative_top3=float(np.mean([g['history_relative_top3_hit'] for g in relative_groups])) if relative_groups else None
    MODEL_DIR.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    joblib.dump(model,MODEL_DIR/'crop_yield_model.joblib')
    joblib.dump(relative_model,MODEL_DIR/'crop_relative_model.joblib')
    test.to_csv(REPORTS/'temporal_holdout_predictions.csv',index=False)
    pd.DataFrame(groups).to_csv(REPORTS/'ranking_holdout.csv',index=False)
    names=model.named_steps['features'].get_feature_names_out()
    importances=model.named_steps['model'].feature_importances_
    imp=pd.DataFrame({'feature':names,'importance':importances}).sort_values('importance',ascending=False)
    imp.to_csv(REPORTS/'model_feature_importance.csv',index=False)
    result={'model':'ExtraTreesRegressor (500 trees, minimum leaf 3)','split':{'training_years':[int(train.year.min()),int(train.year.max())],
      'test_years':[int(test.year.min()),int(test.year.max())],'cutoff_exclusive':cutoff},
      'rows':{'train':len(train),'test':len(test)},'target':'yield_t_ha = crop production tonnes / crop area hectares',
      'regression_metrics':{'raw_yield_model':model_metrics,'previous_3_year_crop_yield_baseline':baseline,'training_median_baseline':median_metrics,
        'relative_yield_model':relative_metrics,'relative_yield_median_100_baseline':relative_median_metrics},
      'ranking_metrics':{'groups':len(groups),'top1_match_to_best_observed_crop':top1,'top3_match_to_best_observed_crop':top3,'previous_yield_top1_baseline':hist_top1},
      'relative_suitability_metrics':{'groups':len(relative_groups),'top1_match_to_best_relative_yield_crop':relative_top1,'top3_match_to_best_relative_yield_crop':relative_top3,
        'raw_yield_model_relative_top1':raw_relative_top1,'raw_yield_model_relative_top3':raw_relative_top3,
        'previous_yield_history_relative_top1':history_relative_top1,'previous_yield_history_relative_top3':history_relative_top3,
        'definition':'yield / that crop-season training median; higher means a stronger yield relative to that crop-season historical level. Dashboard ranking uses raw-yield ExtraTrees predictions divided by training medians; the direct index regressor is retained only as an experimental comparator.'},
      'top_features':imp.head(15).to_dict('records'),
      'limits':['Evaluation is temporal but covers only three districts and three held-out years.','The best observed crop is only the best among crops recorded as planted; this does not establish counterfactual yield for unplanted crops or prove farm-level suitability.','Scores describe district-level historical ranking, not a guarantee for a specific field.']}
    (MODEL_DIR/'model_metadata.json').write_text(json.dumps({'feature_columns':xcols,'numeric_columns':numeric,'categorical_columns':categorical,
      'training_max_year':int(train.year.max()),'latest_feature_year':int(df.year.max()),
      'raw_model':'crop_yield_model.joblib','relative_model':'crop_relative_model.joblib',
      'dashboard_ranking':'raw predicted yield divided by crop-season median calculated on training rows; the direct relative-index model is experimental and not used for the dashboard ranking',
      'crop_season_training_medians':[{'season':s,'crop':c,'median_yield_t_ha':float(v)} for (s,c),v in crop_baselines.items()]},indent=2),encoding='utf-8')
    (REPORTS/'evaluation_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Temporal holdout evaluation','',f"Training years: {train.year.min()}–{train.year.max()}; test years: {test.year.min()}–{test.year.max()}.",'',
      '## Yield regression (tonnes/hectare)','', '| Model | MAE | RMSE | R² |','|---|---:|---:|---:|']
    for name, m in [('Raw-yield ExtraTrees',model_metrics),('Prior 3-year crop yield',baseline),('Training median',median_metrics)]:
        if m: lines.append(f"| {name} | {m['mae_t_ha']:.3f} | {m['rmse_t_ha']:.3f} | {m['r2']:.3f} |")
    lines += ['', '## Suitability ranking check','',f"Top-1 match: {top1:.1%} across {len(groups)} district-year-season groups." if top1 is not None else 'Top-1 unavailable.',
      f"Top-3 contains the best recorded crop: {top3:.1%}." if top3 is not None else '',
      f"Prior-yield baseline top-1: {hist_top1:.1%}." if hist_top1 is not None else '', '',
      f"Relative top-1: direct index model {relative_top1:.1%}, raw-yield model {raw_relative_top1:.1%}, prior-yield history {history_relative_top1:.1%}." if relative_top1 is not None else '',
      f"Relative top-3: direct index model {relative_top3:.1%}, raw-yield model {raw_relative_top3:.1%}, prior-yield history {history_relative_top3:.1%}." if relative_top1 is not None else '',
      f"Direct relative-index model MAE: {relative_metrics['mae_index']:.3f}; constant 100% baseline MAE: {relative_median_metrics['mae_index']:.3f}.",
      'Relative-yield ranking divides each crop’s predicted yield by the crop-season median in training data, so crops are compared with their own historic yield scale.', '',
      'These rankings compare only crops that have an observed yield record in each test group. They do not prove performance for a crop that was not planted.']
    (REPORTS/'evaluation_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
