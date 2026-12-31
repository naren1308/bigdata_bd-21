"""Spark MLlib exported margins and exact finite-background interventional SHAP."""
from pathlib import Path
import json,io
import numpy as np
from compare_spark import parse_trees
from leaf_shap import explain,masked_score

class TreeText:
    def __init__(self,value):
        self.value=value
    def read_text(self):
        return self.value

class Frozen:
    def __init__(self,file):
        self.file=file
        self.meta=json.loads(file.read_text())
        self.linear='weights' in self.meta
        if self.linear:
            self.w=np.array(self.meta['weights'])
            self.b=self.meta['intercept']
        else:
            self.structure=TreeText(self.meta['trees'])
            self.b=0.
    def score(self,x):
        if self.linear:return x@self.w+self.b
        out=np.zeros(len(x))
        for path,indices,code,weight in parse_trees(self.structure,x):
            out[code==0]+=weight
        return out
    def predict(self,x):
        return (self.score(x)>0).astype(int)
    def explain(self,x,bg):
        if self.linear:
            self.center=bg.mean(0)
            phi=(x-self.center)*self.w
            baseline=self.center@self.w+self.b
        else:
            if not hasattr(self,'paths') or self.points is not x:
                self.paths=parse_trees(self.structure,x)
                self.points=x
            phi,self.cache=explain(self.paths,bg,x,spark=True)
            baseline=sum(w*h[0] for _,_,w,h in self.cache)
        if not hasattr(self,'raw') or self.last is not x:
            self.raw=self.score(x)
            self.last=x
        err=float(abs(phi.sum(1)+baseline-self.raw).max())
        if err>1e-5 or not np.isfinite(err):raise ArithmeticError(err)
        self.error=err
        return phi
    def masked(self,x,index,keep):
        if self.linear:
            return self.b+self.center@self.w+(x[index][:,keep]-self.center[keep])@self.w[keep]
        return masked_score(self.cache,keep,self.b,len(x))[index]
