"""Fit locally on development rows"""
from itertools import product
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier
from analyze import ROOT, SEED
from tune_xgboost import cutoff_by_f1, metrics, save_atomic


OUTPUT = ROOT / "results/04_advanced_models"
FEATURES = [f"x{i}" for i in range(1, 11)]


def split_point(x, signal, mask):
    """Change point maximizing between-group variation in outcome and slope proxies."""
    values = x[mask]
    order = np.argsort(values)
    values = values[order]
    scores = signal[mask][order]
    total = scores.sum(axis=0)
    n = len(values)
    positions = np.arange(1, n)
    keep = (positions >= max(50, n // 12)) & (positions <= n - max(50, n // 12)) & (np.diff(values) > 0)
    k = positions[keep]
    centered = scores.cumsum(axis=0)[:-1][keep] - (k / n)[:, None] * total
    objective = (centered**2).sum(axis=1) / (k * (n-k))
    i = k[np.argmax(objective)]
    return (values[i-1] + values[i]) / 2


class ChangePoints:
    def fit(self, x, y):
        a,b,c,h,g,u,v,_,_,_ = x.T
        centered = y - y.mean()
        signal = centered[:, None] * np.column_stack((np.ones(len(x)), u, v))
        self.first = split_point(a, centered[:,None], np.ones(len(x), dtype=bool))
        pos = a > self.first
        self.bpos = split_point(b, signal, pos & (g != 2))
        self.cpos = split_point(c, signal, pos & (g != 2) & (b > self.bpos))
        self.bneg = split_point(b, signal, ~pos & (h == 1))
        self.cneg = split_point(c, signal, ~pos & (h == 0))
        return self

    def groups(self, x):
        a,b,c,h,g = x.T[:5]
        pos = a > self.first
        high_b = b > np.where(pos, self.bpos, self.bneg)
        high_c = c > np.where(pos, self.cpos, self.cneg)
        return pos, high_b, high_c, h.astype(int), (g == 2)


def expanded(x, cuts, recipe):
    a,b,c,h,g,u,v,_,_,_ = x.T
    pos, high_b, high_c, _, special = cuts.groups(x)
    direction = np.where(special | (high_b & ~high_c), 1, -1)
    signed_gap = direction * (u-v)
    common = [pos, high_b, high_c, h, special, u, v, u-v, u+v, signed_gap,
              pos*signed_gap, high_c*u, high_b*v, h*u, h*v]
    if recipe == "gates":
        return np.column_stack(common)
    curves = [u*u, v*v, u*v, np.hypot(u,v), np.abs(u-v), np.abs(u+v),
              (u+v)*(u-v), np.maximum(u,v), np.minimum(u,v)]
    return np.column_stack(common + curves)


def logistic_basis(x, cuts, quadratic):
    pos, b, c, h, special = cuts.groups(x)
    u,v = x[:,5],x[:,6]
    base = [np.ones(len(x)), u, v]
    if quadratic:
        base += [u*u-1, v*v-1, u*v]
    base = np.column_stack(base)
    # Share lower-order slopes across groups, and allow fully stratified deviations
    groups = [pos.astype(int), 2*pos+b, 2*pos+c, 2*pos+h, 2*pos+special,
              4*pos+2*b+c, 4*pos+2*h+special,
              16*pos+8*b+4*c+2*h+special]
    sizes = [2,4,4,4,4,8,8,32]
    row = np.repeat(np.arange(len(x)), base.shape[1])
    blocks = [sparse.csr_matrix(base)]
    for group,size in zip(groups,sizes):
        col = (group[:,None]*base.shape[1] + np.arange(base.shape[1])).ravel()
        blocks.append(sparse.csr_matrix((base.ravel(),(row,col)),shape=(len(x),size*base.shape[1])))
    return sparse.hstack(blocks,format="csr")


def get_data():
    data = pd.read_csv(ROOT / "data" / "train.csv")
    dev, _ = train_test_split(data, test_size=.2, stratify=data.Y, random_state=SEED)
    return dev[FEATURES].to_numpy(), dev.Y.to_numpy()


def group_index(x, cuts):
    pos,b,c,h,special = cuts.groups(x)
    return 16*pos + 8*b + 4*c + 2*h + special


class RegionFeatures:
    def fit(self, x, y):
        self.cuts = ChangePoints().fit(x,y)
        code = group_index(x,self.cuts)
        self.slopes = np.empty((32,2))
        for group in range(32):
            mask = code == group
            uv = x[mask,5:7]
            if len(uv) < 5:
                self.slopes[group] = 0
                continue
            uv = uv - uv.mean(axis=0)
            self.slopes[group] = np.linalg.solve(uv.T @ uv + 10*np.eye(2), uv.T @ (y[mask]-y[mask].mean()))
        return self

    def aligned(self, x):
        slopes = self.slopes[group_index(x,self.cuts)]
        oriented = np.where(slopes >= 0,1,-1)*x[:,5:7]
        return np.column_stack((oriented, oriented.sum(axis=1), oriented[:,0]-oriented[:,1]))

    def trees(self,x,recipe):
        if recipe in ("gates","curves"):
            return expanded(x,self.cuts,recipe)
        projected = self.aligned(x)
        parts = [expanded(x,self.cuts,"gates"), projected, x[:,1:3]]
        if recipe == "aligned_full":
            parts += [x, projected[:,:2]**2, np.prod(projected[:,:2],axis=1)]
        return np.column_stack(parts)

    def linear(self,x,kind):
        if kind in ("regional_linear","regional_quadratic"):
            return logistic_basis(x,self.cuts,kind=="regional_quadratic")
        # Shared aligned slopes stabilize small regions, with shrunken region-specific effects.
        projected = self.aligned(x)[:,:2]
        b,c=x[:,1],x[:,2]
        extras=np.column_stack((projected, b,c, np.maximum(c,0),np.maximum(b,0)))
        return sparse.hstack((logistic_basis(x,self.cuts,False),extras),format="csr")


TREE_PROFILES = {
    "shallow": dict(max_depth=2, learning_rate=.07, reg_lambda=3, min_child_weight=8),
    "medium": dict(max_depth=4, learning_rate=.045, reg_lambda=5, min_child_weight=8, subsample=.85),
    "deep": dict(max_depth=6, learning_rate=.04, reg_lambda=8, min_child_weight=12, subsample=.85),
    "leafwise": dict(max_depth=0, grow_policy="lossguide",max_leaves=24,learning_rate=.06,
                     reg_lambda=4,min_child_weight=10,subsample=.9),
}
PLAIN_ROUNDS = (80,180,360)
OFFSET_ROUNDS = (10,40,100)
LOGITS = ("regional_linear","regional_quadratic","aligned_linear")


def specs():
    for kind,strength in product(LOGITS,(.1,1.0)):
        yield ("logistic",kind,"none",0,strength)
    for recipe,profile,trees in product(("gates","curves","aligned","aligned_full"),TREE_PROFILES,PLAIN_ROUNDS):
        yield ("XGBoost",recipe,profile,trees,0.)
    for recipe,profile,trees in product(("aligned","aligned_full"),("shallow","medium"),OFFSET_ROUNDS):
        yield ("logistic + XGBoost",recipe,profile,trees,.1)


def new_logistic(strength):
    return LogisticRegression(C=strength,solver="liblinear",max_iter=250,random_state=SEED)


def new_tree(profile,trees):
    return XGBClassifier(**TREE_PROFILES[profile],n_estimators=trees,tree_method="hist",n_jobs=2,random_state=SEED)


def score_split(x,y,train,valid,settings):
    xt,xv=x[train],x[valid]
    regions=RegionFeatures().fit(xt,y[train])
    output={}
    for kind in LOGITS:
        a,b=regions.linear(xt,kind),regions.linear(xv,kind)
        for strength in (.1,1.):
            m=new_logistic(strength).fit(a,y[train])
            output[("logistic",kind,"none",0,strength)]=m.predict_proba(b)[:,1]
            if kind=="aligned_linear" and strength==.1:
                offset_train=m.decision_function(a)
                offset_valid=m.decision_function(b)
    # A fitted sequence supplies several boosting lengths without repeating tree construction
    for recipe in ("gates","curves","aligned","aligned_full"):
        a,b=regions.trees(xt,recipe),regions.trees(xv,recipe)
        for family,profile,strength in dict.fromkeys((f,p,s) for f,r,p,n,s in settings if r==recipe):
            offset=family=="logistic + XGBoost"
            rounds=OFFSET_ROUNDS if offset else PLAIN_ROUNDS
            m=new_tree(profile,max(rounds)).fit(a,y[train],base_margin=offset_train if offset else None)
            for n in rounds:
                output[(family,recipe,profile,n,strength)]=m.predict_proba(
                    b,base_margin=offset_valid if offset else None,iteration_range=(0,n))[:,1]
    return np.column_stack([output[key] for key in settings])


class DevelopmentModel:
    """Pack preprocessing, offsets, model and cutoff for raw predictor data frames."""
    def fit(self, x, y, setting, cutoff):
        self.setting=setting
        self.cutoff=float(cutoff)
        family,recipe,profile,trees,strength=setting
        self.regions=RegionFeatures().fit(x,y)
        offset=None
        if family!="XGBoost":
            kind=recipe if family=="logistic" else "aligned_linear"
            basis=self.regions.linear(x,kind)
            self.logit=new_logistic(strength).fit(basis,y)
            offset=self.logit.decision_function(basis)
        if family!="logistic":
            self.tree=new_tree(profile,trees).fit(self.regions.trees(x,recipe),y,base_margin=offset)
        return self

    def predict_proba(self,frame):
        x=frame[FEATURES].to_numpy()
        family,recipe,_,_,_=self.setting
        if family=="logistic":
            return self.logit.predict_proba(self.regions.linear(x,recipe))
        offset=None
        if family=="logistic + XGBoost":
            offset=self.logit.decision_function(self.regions.linear(x,"aligned_linear"))
        return self.tree.predict_proba(self.regions.trees(x,recipe),base_margin=offset)

    def predict(self,frame):
        return (self.predict_proba(frame)[:,1]>=self.cutoff).astype(int)


KEYS=["family","features","tree_profile","trees","C"]


def save_table(data,name):
    save_atomic(OUTPUT/name,lambda path:data.to_csv(path,index=False))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    x,y=get_data()
    settings=list(specs())
    outer=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(x,y))
    oof=np.empty((len(y),len(settings)))
    rows=[]
    for fold,(train,valid) in enumerate(outer,1):
        inner=StratifiedKFold(3,shuffle=True,random_state=SEED+fold)
        inner_scores=np.empty((len(train),len(settings)))
        for a,b in inner.split(x[train],y[train]):
            inner_scores[b]=score_split(x,y,train[a],train[b],settings)
        oof[valid]=score_split(x,y,train,valid,settings)
        for i,key in enumerate(settings):
            cutoff,inner_f1=cutoff_by_f1(y[train],inner_scores[:,i])
            rows.append(dict(fold=fold,**dict(zip(KEYS,key)),inner_f1=inner_f1,cutoff=cutoff,
                             **metrics(y[valid],oof[valid,i],cutoff)))
        print(f"Fold {fold}/5 complete ({len(settings)} settings).",flush=True)
    scores=pd.DataFrame(rows)
    save_table(scores,"fold_scores.csv")
    matrix=scores.groupby(KEYS,sort=False).agg(mean_f1=("f1","mean"),mean_precision=("precision","mean"),
            mean_recall=("recall","mean"),folds_above_target=("f1",lambda s:(s>.7).sum())).reset_index()
    save_table(matrix.sort_values("mean_f1",ascending=False),"search_matrix.csv")
    selected=[]
    for family in ["all","XGBoost","logistic","logistic + XGBoost"]:
        subset=scores if family=="all" else scores[scores.family==family]
        selected.append(subset.loc[subset.groupby("fold").inner_f1.idxmax()].assign(search=family))
    nested=pd.concat(selected)
    save_table(nested,"nested_selection.csv")
    print(nested.groupby("search")[["f1","precision","recall"]].mean().to_string(),flush=True)

    # Select one setting per family using out-of-fold development predictions.
    candidates = []
    for family in ("XGBoost", "logistic", "logistic + XGBoost"):
        options=[]
        for i,key in enumerate(settings):
            if key[0]==family:
                cutoff,dev_f1=cutoff_by_f1(y,oof[:,i])
                options.append((dev_f1,i,float(cutoff)))
        _,i,cutoff=max(options,key=lambda row:row[0])
        candidates.append(dict(zip(KEYS, settings[i]), cutoff=cutoff))
    save_table(pd.DataFrame(candidates),"development_models.csv")


if __name__=="__main__":
    main()
