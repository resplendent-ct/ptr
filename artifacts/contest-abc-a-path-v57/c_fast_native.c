#include <math.h>
#include <stddef.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef C_PYTHON_VALIDATION
#include <Python.h>

PyObject *c_tree_node_lists(PyObject *payload){
    if(!PyBytes_CheckExact(payload)||PyBytes_GET_SIZE(payload)%20){
        PyErr_SetString(PyExc_ValueError,"Invalid packed tree bytes");return NULL;
    }
    Py_ssize_t count=PyBytes_GET_SIZE(payload)/20;
    const char *data=PyBytes_AS_STRING(payload);
    PyObject *rows=PyList_New(count);if(!rows)return NULL;
    for(Py_ssize_t i=0;i<count;i++){
        PyObject *row=PyList_New(4);if(!row){Py_DECREF(rows);return NULL;}
        PyList_SET_ITEM(rows,i,row);
        for(int j=0;j<3;j++){
            int32_t value;memcpy(&value,data+20*i+4*j,4);
            PyObject *item=PyLong_FromLong(value);
            if(!item){Py_DECREF(rows);return NULL;}PyList_SET_ITEM(row,j,item);
        }
        double value;memcpy(&value,data+20*i+12,8);
        PyObject *item=PyFloat_FromDouble(value);
        if(!item){Py_DECREF(rows);return NULL;}PyList_SET_ITEM(row,3,item);
    }
    return rows;
}

/* Called through PyDLL, which holds the GIL while inspecting Python objects. */
int c_validate_tree_nodes(PyObject *roots,PyObject *nodes,int features){
    if(!PyList_CheckExact(roots)||!PyList_CheckExact(nodes))return -1;
    Py_ssize_t n=PyList_GET_SIZE(nodes),trees=PyList_GET_SIZE(roots);
    unsigned char *reached=calloc((size_t)n,1);
    if(!reached)return -1;
    int status=0;
    for(Py_ssize_t t=0;t<trees;t++){
        Py_ssize_t start=PyLong_AsSsize_t(PyList_GET_ITEM(roots,t));
        Py_ssize_t end=t+1<trees?PyLong_AsSsize_t(PyList_GET_ITEM(roots,t+1)):n;
        if(PyErr_Occurred()){PyErr_Clear();status=4;goto done;}
        if(start<0||start>=end||end>n){status=4;goto done;}
        reached[start]=1;
        for(Py_ssize_t i=start;i<end;i++){
            PyObject *row=PyList_GET_ITEM(nodes,i);
            if(!PyList_CheckExact(row)){status=PyList_Check(row)?-1:1;goto done;}
            if(PyList_GET_SIZE(row)!=4){status=1;goto done;}
            PyObject *fo=PyList_GET_ITEM(row,0),*lo=PyList_GET_ITEM(row,1),*ro=PyList_GET_ITEM(row,2),*to=PyList_GET_ITEM(row,3);
            if(!PyLong_CheckExact(fo)||!PyLong_CheckExact(lo)||!PyLong_CheckExact(ro)||PyBool_Check(to)||(!PyFloat_Check(to)&&!PyLong_Check(to))){status=2;goto done;}
            Py_ssize_t f=PyLong_AsSsize_t(fo),left=PyLong_AsSsize_t(lo),right=PyLong_AsSsize_t(ro);
            double threshold=PyFloat_AsDouble(to);
            if(PyErr_Occurred()){PyErr_Clear();status=2;goto done;}
            if(f<0||f>=features||!isfinite(threshold)){status=2;goto done;}
            if(!reached[i]){status=3;goto done;}
            if(left==-1&&right==-1)continue;
            if(left<=i||left>=end||right<=i||right>=end||left==right||reached[left]||reached[right]){status=4;goto done;}
            reached[left]=reached[right]=1;
        }
    }
done:
    free(reached);return status;
}
#endif

/* Exact row permutation with one temporary row instead of a full matrix. */
int c_permute_source_rows(double *x,double *y,const int64_t *order,size_t rows,size_t columns){
    unsigned char *seen=calloc(rows,1);
    double *temporary=malloc(columns*sizeof(double));
    if(!seen||!temporary){free(seen);free(temporary);return 0;}
    for(size_t i=0;i<rows;i++){
        if(order[i]<0||(uint64_t)order[i]>=rows||seen[order[i]]){free(seen);free(temporary);return 0;}
        seen[order[i]]=1;
    }
    memset(seen,0,rows);
    for(size_t i=0;i<rows;i++)if(!seen[i]){
        memcpy(temporary,x+i*columns,columns*sizeof(double));double target=y[i];size_t at=i;
        for(;;){
            size_t next=(size_t)order[at];seen[at]=1;
            if(next==i){memcpy(x+at*columns,temporary,columns*sizeof(double));y[at]=target;break;}
            memcpy(x+at*columns,x+next*columns,columns*sizeof(double));y[at]=y[next];at=next;
        }
    }
    free(seen);free(temporary);return 1;
}

typedef struct {double threshold; int32_t left,right,feature,padding;} PackedNode;
_Static_assert(sizeof(PackedNode)==24,"Unexpected packed node layout");
static inline int packed_next(const PackedNode *nodes,int at,const double *row){
    const PackedNode *n=nodes+at;
    return n->left<0 ? at : row[n->feature]<=n->threshold ? n->left : n->right;
}
void c_packed_forest_trees(const double *x,size_t rows,size_t width,const PackedNode *nodes,const double *roots,const double *values,int count,double intercept,double *out){
    for(size_t i=0;i<rows;i++)out[i]=intercept;
    for(int tree=0;tree<count;tree++){
        int root=(int)roots[tree];size_t i=0;
        for(;i+3<rows;i+=4){
            int a=root,b=root,c=root,d=root;
            const double *r=x+i*width;
            while(nodes[a].left>=0 || nodes[b].left>=0 || nodes[c].left>=0 || nodes[d].left>=0){
                a=packed_next(nodes,a,r);b=packed_next(nodes,b,r+width);
                c=packed_next(nodes,c,r+2*width);d=packed_next(nodes,d,r+3*width);
            }
            out[i]+=values[a];out[i+1]+=values[b];out[i+2]+=values[c];out[i+3]+=values[d];
        }
        for(;i<rows;i++){
            int at=root;const double *row=x+i*width;
            while(nodes[at].left>=0)at=packed_next(nodes,at,row);
            out[i]+=values[at];
        }
    }
}
typedef struct {
    const double *x,*roots,*values;const PackedNode *nodes;double *out,intercept;
    size_t rows,width;int count;
} PackedForestJob;
static void *packed_forest_job(void *argument){
    PackedForestJob *j=argument;
    c_packed_forest_trees(j->x,j->rows,j->width,j->nodes,j->roots,j->values,j->count,j->intercept,j->out);
    return NULL;
}
void c_packed_forest_parallel(const double *x,size_t rows,size_t width,const PackedNode *nodes,const double *roots,const double *values,int count,double intercept,double *out){
    if(rows<10000){c_packed_forest_trees(x,rows,width,nodes,roots,values,count,intercept,out);return;}
    size_t half=rows/2;pthread_t thread;
    PackedForestJob left={x,roots,values,nodes,out,intercept,half,width,count};
    int started=pthread_create(&thread,NULL,packed_forest_job,&left)==0;
    c_packed_forest_trees(x+half*width,rows-half,width,nodes,roots,values,count,intercept,out+half);
    if(started)pthread_join(thread,NULL);else packed_forest_job(&left);
}

/* Numeric execution only: all fitted numbers arrive from the selected model. */
typedef struct {
    const double *condition, *guard, *recovery;
    const double *mean, *scale, *w1, *b1, *w2, *b2;
    const double *ref_mean, *ref_scale, *ref_w1, *ref_b1, *ref_w2, *ref_b2;
    const double *rec_nodes, *rec_roots, *rec_values, *rec_weights;
    const double *native_nodes, *native_roots, *native_values;
    const double *rec_refined_values;
    int hidden, ref_hidden, rec_trees, native_trees, digits;
    double target_mean, target_scale, ref_target_mean, ref_target_scale;
    double cap, rec_intercept, native_intercept;
} Context;

static double clip(double x,double lo,double hi) {return x<lo?lo:x>hi?hi:x;}
static int condition(const double *x,const double *c,double *z) {
    double u[3],best=INFINITY; int label=0;
    for(int j=0;j<3;j++)u[j]=(x[(int)c[j]]-c[24+j])/c[27+j];
    for(int k=0;k<6;k++) {
        double distance=0.;
        for(int j=0;j<3;j++){double d=u[j]-c[30+3*k+j];distance+=d*d;}
        if(distance<best){best=distance;label=k;}
    }
    for(int j=0;j<21;j++)z[j]=(x[(int)c[3+j]]-c[48+21*label+j])/c[174+21*label+j];
    return label;
}
static double network(const double *x,int inputs,int hidden,const double *w1,const double *b1,const double *w2,const double *b2,double mean,double scale) {
    double result=b2[0];
    for(int k=0;k<hidden;k++) {
        double h=b1[k];for(int j=0;j<inputs;j++)h+=x[j]*w1[j*hidden+k];
        result+=tanh(h)*w2[k];
    }
    return fmax(0.,result*scale+mean);
}
static double forest(const double *x,const double *nodes,const double *roots,const double *values,int count,double intercept) {
    double result=intercept;
    for(int t=0;t<count;t++) {
        int at=(int)roots[t];
        while(nodes[4*at+1]>=0.)at=(int)nodes[4*at+(x[(int)nodes[4*at]]<=nodes[4*at+3]?1:2)];
        result+=values[at];
    }
    return result;
}
void c_forest_rows(const double *x,size_t rows,size_t width,const double *nodes,const double *roots,const double *values,int count,double intercept,double *out) {
    for(size_t i=0;i<rows;i++)out[i]=forest(x+i*width,nodes,roots,values,count,intercept);
}
void c_forest_trees(const double *x,size_t rows,size_t width,const double *nodes,const double *roots,const double *values,int count,double intercept,double *out) {
    for(size_t i=0;i<rows;i++)out[i]=intercept;
    for(int t=0;t<count;t++)for(size_t i=0;i<rows;i++) {
        int at=(int)roots[t];const double *row=x+i*width;
        while(nodes[4*at+1]>=0.)at=(int)nodes[4*at+(row[(int)nodes[4*at]]<=nodes[4*at+3]?1:2)];
        out[i]+=values[at];
    }
}
typedef struct {
    const double *x,*nodes,*roots,*values;double *out,intercept;
    size_t rows,width;int count;
} ForestJob;
static void *forest_job(void *argument) {
    ForestJob *j=(ForestJob *)argument;
    c_forest_trees(j->x,j->rows,j->width,j->nodes,j->roots,j->values,j->count,j->intercept,j->out);
    return NULL;
}
void c_forest_parallel(const double *x,size_t rows,size_t width,const double *nodes,const double *roots,const double *values,int count,double intercept,double *out) {
    if(rows<10000){c_forest_trees(x,rows,width,nodes,roots,values,count,intercept,out);return;}
    size_t half=rows/2;pthread_t thread;
    ForestJob left={x,nodes,roots,values,out,intercept,half,width,count};
    int started=pthread_create(&thread,NULL,forest_job,&left)==0;
    c_forest_trees(x+half*width,rows-half,width,nodes,roots,values,count,intercept,out+half);
    if(started)pthread_join(thread,NULL);else forest_job(&left);
}
void c_predict_v50(const Context *c,const double *inputs,size_t count,double bound_strength,double rec_strength,double native_strength,double *result) {
    for(size_t row=0;row<count;row++) {
        const double *x=inputs+24*row;double z[21],residual[21],normalized[24],features[74];
        int label=condition(x,c->guard,z);double distance=0.;
        const double *precision=c->guard+300+441*label;
        for(int j=0;j<21;j++) {
            double sum=0.;for(int k=0;k<21;k++)sum+=z[k]*precision[k*21+j];
            distance+=sum*z[j];residual[j]=sum/sqrt(precision[j*21+j]);
        }
        int strong=distance>2.*c->recovery[399+label];
        for(int j=0;j<21;j++) {
            double sensor=x[(int)c->guard[3+j]],pad=c->recovery[378+j];
            if(c->recovery[252+21*label+j] && (sensor<c->recovery[21*label+j]-pad || sensor>c->recovery[126+21*label+j]+pad))strong=1;
        }
        int outside=(distance>c->guard[2946+label]) || (rec_strength>0. && strong);
        for(int j=0;j<24;j++)normalized[j]=clip((x[j]-c->ref_mean[j])/c->ref_scale[j],-10.,10.);
        double raw=network(normalized,24,c->ref_hidden,c->ref_w1,c->ref_b1,c->ref_w2,c->ref_b2,c->ref_target_mean,c->ref_target_scale);
        double base;
        if(outside)base=raw+bound_strength*(fmin(raw,c->cap)-raw);
        else {
            double live[51],sensors[21];int own=condition(x,c->condition,sensors);
            for(int j=0;j<24;j++)live[j]=clip((x[j]-c->mean[j])/c->scale[j],-10.,10.);
            for(int j=0;j<21;j++)live[24+j]=clip((clip(sensors[j],-10.,10.)-c->mean[24+j])/c->scale[24+j],-10.,10.);
            for(int j=0;j<6;j++)live[45+j]=clip(((j==own?1.:0.)-c->mean[45+j])/c->scale[45+j],-10.,10.);
            base=network(live,51,c->hidden,c->w1,c->b1,c->w2,c->b2,c->target_mean,c->target_scale);
        }
        if((outside && strong && rec_strength>0.) || ((!outside || !strong) && native_strength>0.)) {
            for(int j=0;j<21;j++)features[j]=copysign(log1p(fabs(z[j])),z[j]);
            for(int j=0;j<24;j++)features[21+j]=normalized[j];
            for(int j=0;j<6;j++)features[45+j]=j==label?1.:0.;
            features[51]=raw;features[52]=log1p(distance);
            for(int j=0;j<21;j++)features[53+j]=copysign(log1p(fabs(residual[j])),residual[j]);
            if(c->digits>=0){double multiplier=pow(10.,c->digits);for(int j=0;j<74;j++)features[j]=nearbyint(features[j]*multiplier)/multiplier;}
            if(outside && strong) {
                double delta=forest(features,c->rec_nodes,c->rec_roots,c->rec_values,c->rec_trees,c->rec_intercept);
                double desired=clip(fmin(raw,c->cap)+.5*delta,0.,c->cap);delta=desired-raw;
                int band=0;while(band<8 && raw>=c->recovery[405+band])band++;
                double target=clip(raw+c->rec_weights[2*band+(delta<0.)]*delta,0.,c->cap);
                if(c->rec_refined_values && raw>=c->cap){
                    double revised=forest(features,c->rec_nodes,c->rec_roots,c->rec_refined_values,c->rec_trees,c->rec_intercept);
                    double change=clip(fmin(raw,c->cap)+.5*revised,0.,c->cap)-raw;
                    target=fmin(target,clip(raw+c->rec_weights[2*band+(change<0.)]*change,0.,c->cap));
                }
                base=rec_strength==1.?target:base+rec_strength*(target-base);
            } else {
                double fixed=clip(raw+forest(features,c->native_nodes,c->native_roots,c->native_values,c->native_trees,c->native_intercept),0.,c->cap);
                base=(1.-native_strength)*fmax(0.,base)+native_strength*fixed;
            }
        }
        result[row]=base;
    }
}
/* Preserve the Python coordinate-update arithmetic and row accumulation order. */
int c_leaf_refine(const unsigned short *leaves, size_t trees, size_t rows,
                  size_t count, const double *original, double *values,
                  const double *target, double *fitted, double cap,
                  double rate, double ridge, int passes) {
    double *gradient=calloc(count,sizeof(double));
    double *delta=calloc(count,sizeof(double));
    unsigned int *counts=calloc(count,sizeof(unsigned int));
    if(!gradient || !delta || !counts){free(gradient);free(delta);free(counts);return 0;}
    for(int pass=0;pass<passes;pass++)for(size_t tree=0;tree<trees;tree++){
        const unsigned short *ids=leaves+tree*rows;
        memset(gradient,0,count*sizeof(double));
        memset(counts,0,count*sizeof(unsigned int));
        for(size_t i=0;i<rows;i++)if(fitted[i]>0. && fitted[i]<cap){
            gradient[ids[i]]+=target[i]-fitted[i];counts[ids[i]]++;
        }
        for(size_t j=0;j<count;j++){
            delta[j]=counts[j] ? rate*(gradient[j]-ridge*(values[j]-original[j]))/((double)counts[j]+ridge) : 0.;
            values[j]+=delta[j];
        }
        for(size_t i=0;i<rows;i++)fitted[i]+=delta[ids[i]];
    }
    free(gradient);free(delta);free(counts);return 1;
}

typedef struct {double *parameter,*first,*second; const double *gradient; size_t count;} AdamTensor;
void c_adam_update(AdamTensor *tensors, size_t tensors_count,
                   double clip, double rate, double bias1, double bias2){
    for(size_t k=0;k<tensors_count;k++){
        AdamTensor *t=tensors+k;
        for(size_t i=0;i<t->count;i++){
            double g=t->gradient[i]*clip;
            double first=.9*t->first[i]+.1*g;
            double second=.999*t->second[i]+.001*g*g;
            t->first[i]=first;t->second[i]=second;
            t->parameter[i]-=rate*(first/bias1)/(sqrt(second/bias2)+1e-8);
        }
    }
}
