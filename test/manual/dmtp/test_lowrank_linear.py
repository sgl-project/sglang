import unittest
import torch
from sglang.srt.speculative.mtp_prefix_contract import MTPPrefixConditioner


class LowRankLinearTest(unittest.TestCase):
    def test_no_silu_and_only_t1_changed(self):
        torch.manual_seed(42)
        for dtype in (torch.float32,torch.bfloat16):
            model=MTPPrefixConditioner(64,16,1e-6,linear=True).to(dtype)
            for bs in (1,2,8,32):
                x=torch.randn(bs,8,64,dtype=dtype);h=torch.randn(bs,64,dtype=dtype)
                norm=(h.float()*(h.float().square().mean(-1,keepdim=True)+1e-6).rsqrt()).to(dtype)
                delta=torch.nn.functional.linear(torch.nn.functional.linear(norm,model.down.weight),model.up.weight)
                want=x.clone();want[:,1]+=delta
                torch.testing.assert_close(model(x,h),want,atol=0,rtol=0)
            self.assertEqual(set(model.state_dict()),{'down.weight','up.weight'})
            old=MTPPrefixConditioner(64,16,1e-6).to(dtype)
            old.load_state_dict(model.state_dict())
            self.assertFalse(torch.equal(old(x,h),model(x,h)))


if __name__=='__main__':unittest.main()
