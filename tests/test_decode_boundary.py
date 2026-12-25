import sys
from types import SimpleNamespace as NS
import pytest
from comfy_execution.utils import CurrentNodeContext
from .test_profile_replay import n, Ring, Replay, G, S, DEV, profiles


def node(kind, **links):
    return dict(class_type=kind,inputs=links)


@pytest.mark.parametrize("kind",["KSampler","KSamplerAdvanced","SamplerCustom","SamplerCustomAdvanced"])
@pytest.mark.parametrize("decoder",["VAEDecode","VAEDecodeTiled"])
def test_graph(kind,decoder):
    g={"a":node(kind),"b":node(decoder,samples=["a",0])}
    assert n._decode_boundary(g,"a") is True
    g["c"]=node("LatentUpscale",samples=["a",0])
    g["d"]=node("KSampler",latent_image=["c",0])
    assert n._decode_boundary(g,"a") is False
    g["e"]=node(decoder,samples=["d",0])
    assert n._decode_boundary(g,"d") is True
    g["c"]=node("CustomUnknown",x=["a",0])
    assert n._decode_boundary(g,"a") is None
    assert n._decode_boundary(g,"missing") is None


@pytest.mark.parametrize("gpu,first,final",[(12,9,20),(16,13,24),(24,17,24),(32,22,24)])
def test_live_trim(monkeypatch,gpu,first,final):
    sim=Replay(monkeypatch)
    sim.total=gpu*G
    ring=sim.ring=Ring(0,1)
    g={"1":node("KSampler"),"2":node("VAEDecode",samples=["1",0])}
    jobs=[(0,"job",g)]
    q=NS(get_current_queue_volatile=lambda:(jobs,[]))
    monkeypatch.setitem(sys.modules,"server",NS(PromptServer=NS(instance=NS(prompt_queue=q))))
    def check(job,key,goal):
        with CurrentNodeContext(job,key):
            n._second_pass(ring)
            ring.configure_cache_indices(range(26))
            n._trim_idle_l2(ring,8*G,DEV,profiles.profile_for(sim.total))
            assert len(ring._cache)==26-((goal-8)*G+S-1)//S
    check("job","1",final)
    check("other","1",first)
    g["2"]=node("KSamplerAdvanced",latent_image=["1",0])
    g["3"]=node("SamplerCustomAdvanced",latent_image=["2",0])
    g["4"]=node("VAEDecodeTiled",samples=["3",1])
    check("job","1",first)
    check("job","2",first)
    check("job","3",final)
