import json, statistics, collections, sys
rows=[json.loads(l)["msg"] for l in open(sys.argv[1])]
ev=[r for r in rows if r.get("event") in ("order_created","order_changed","order_deleted")]
trades=[r["data"] for r in rows if r.get("event")=="trade"]
mid=statistics.median(float(t["price"]) for t in trades)
print("approx trade price:",mid)
ids=[r.get("event_id") for r in ev[:5]]; print("event_id samples:",ids)
# lifetimes and distance
created={}; life=[]; dist=collections.Counter(); dels=collections.Counter(); prices=collections.Counter()
for r in ev:
    d=r["data"]; t=int(d["microtimestamp"])
    if r["event"]=="order_created":
        created[d["id"]]=t
        bps=abs(float(d["price"])-mid)/mid*1e4
        dist["<10bps" if bps<10 else "10-100bps" if bps<100 else ">100bps"]+=1
        prices[d["price_str"]]+=1
    if r["event"]=="order_deleted":
        dels["filled(amount_traded>0)" if float(d["amount_traded"])>0 else "cancelled(amount_traded=0)"]+=1
        if d["id"] in created: life.append((t-created[d["id"]])/1000)
print("created orders by distance from price:",dict(dist))
print("deleted:",dict(dels))
if life: print(f"lifetime ms (created&deleted in window): n={len(life)} median={statistics.median(life):.0f} p90={sorted(life)[int(.9*len(life))]:.0f}")
print("top repeated prices:",prices.most_common(3))
