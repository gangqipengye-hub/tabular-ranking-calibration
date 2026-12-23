"""Post-evaluation source check with Arrow, independent of the pandas construction."""
from common import *
import pyarrow as pa
import pyarrow.csv as acsv
import pyarrow.compute as pc

def validate():
    setup()
    assert (PR/"scored_V.json").is_file()
    assert js(PR/"first_evaluation.json")["lock"]==sha(OUT/"choice_lock.json")
    source=js(OUT/"source.json")
    assert sha(ZIP)==source["sha256"]
    data=js(OUT/"split.json")
    # Rebuild each person's row using the archive rather than using the split order.
    cols=["SERIALNO","SPORDER","PINCP","PWGTP","ST"]+NUM+CAT
    schema={k:pa.string() if k=="SERIALNO" else pa.int64() for k in cols}
    fits=0
    states=set()
    pieces=[]
    with zipfile.ZipFile(ZIP) as z:
        for path in source["person_files"]:
            log("Independent read",path)
            with z.open(path) as f:
                scanner=acsv.open_csv(f,read_options=acsv.ReadOptions(block_size=4<<20,use_threads=False),
                            convert_options=acsv.ConvertOptions(column_types=schema,include_columns=cols))
                for batch in scanner:
                    fits+=len(batch)
                    def col(name):return batch.column(batch.schema.get_field_index(name))
                    keep=pc.and_(pc.greater(col("PINCP"),100),pc.greater_equal(col("PWGTP"),1))
                    keep=pc.and_(keep,pc.and_(pc.greater(col("AGEP"),16),pc.greater(col("WKHP"),0)))
                    b=batch.filter(keep)
                    def asnum(k):return pc.fill_null(b.column(b.schema.get_field_index(k)),-1).to_numpy()
                    serial=b.column(b.schema.get_field_index("SERIALNO"))
                    prefix=pc.utf8_slice_codeunits(serial,4,6)
                    lengths=pc.utf8_length(serial)
                    assert (lengths.to_numpy()==13).all()
                    suffix=pc.cast(pc.utf8_slice_codeunits(serial,6),pa.int64()).to_numpy()
                    uid=(suffix+10000000*pc.equal(prefix,"HU").to_numpy(zero_copy_only=False))*1000+asnum("SPORDER")
                    states.update(np.unique(asnum("ST")).tolist())
                    pieces.append((uid,np.column_stack([asnum(k) for k in NUM+CAT]+[asnum("PINCP")>50000]).astype("i4")))
    assert states==set(range(1,57))-{3,7,14,43,52} and len(states)==51
    u=np.concatenate([p[0] for p in pieces])
    a=np.concatenate([p[1] for p in pieces])
    del pieces
    order=np.argsort(u)
    u,a=u[order],a[order]
    assert np.all(np.diff(u)>0)
    assert len(u)==data["eligible"] and fits==data["total_persons"]
    seen=np.zeros(len(u),dtype=bool)
    train=a[np.searchsorted(u,load("train","id"))]
    levels=[np.unique(train[:,3+j]) for j in range(len(CAT))]
    assert [len(x) for x in levels]==[data["categorical_levels"][k] for k in CAT]
    for r in ROLES:
        idx=np.searchsorted(u,load(r,"id"))
        assert np.array_equal(u[idx],load(r,"id")) and not seen[idx].any()
        seen[idx]=True
        assert np.array_equal(a[idx,:3],load(r,"num"))
        assert np.array_equal(a[idx,-1],load(r,"y"))
        cat=load(r,"cat")
        off=0
        for j,v in enumerate(levels):
            # A distinct lookup by integer field value, with -1 for unseen entries.
            values=a[idx,3+j]
            table=np.full(max(v.max(),values.max())+2,-1,dtype="i4")
            table[v+1]=np.arange(len(v))+off
            assert np.array_equal(table[values+1],cat[:,j])
            off+=len(v)
        log("PASS",r,len(idx),"record identifiers, labels and ten input fields")
    assert seen.all()
    log("PASS reparsed",fits,"records and independently recovered",len(u),"eligible unique records")
if __name__=="__main__":validate()
