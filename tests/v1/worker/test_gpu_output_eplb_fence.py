# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.eplb_utils import step_eplb_after
from vllm.v1.worker.gpu.sample.output import SamplerOutput


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fenced", [False, True])
def test_output_fence_includes_gpu_work_enqueued_by_eplb(fenced):
    torch.cuda._sleep(1)
    torch.cuda.synchronize()
    main = torch.cuda.current_stream()
    copy = torch.cuda.Stream()
    unrelated = torch.cuda.Stream()
    page = torch.zeros(1, device="cuda")
    tail_done = torch.cuda.Event()

    class Runner:
        def __init__(self):
            self.main_stream = main
            self.eplb = SimpleNamespace(step=self.post_step)
            self.early_event = None

        @step_eplb_after()
        def sample_tokens(self):
            ids = torch.tensor([[123]], dtype=torch.int64, device="cuda")
            counts = torch.ones(1, dtype=torch.int32, device="cuda")
            sampler = SamplerOutput(ids, None, None, counts, torch.zeros_like(counts))
            model = ModelRunnerOutput(
                req_ids=["request"], req_id_to_index={"request": 0}
            )
            output = AsyncOutput(model, sampler, counts, main, copy, False, None)
            if fenced:
                output.fence_gpu_step(main)
                self.early_event = output.compute_completion_event
            return output

        def post_step(self, **kwargs):
            # The controller's GPU work follows the runner's early fence.
            torch.cuda._sleep(200_000_000)
            page.fill_(7)
            tail_done.record(main)

    runner = Runner()
    output = runner.sample_tokens()
    unrelated_done = torch.cuda.Event()
    with torch.cuda.stream(unrelated):
        torch.cuda._sleep(1_000_000_000)
        unrelated_done.record(unrelated)

    actual = output.get_output()
    tail_complete = tail_done.query()
    other_complete = unrelated_done.query()
    torch.cuda.synchronize()

    assert actual.sampled_token_ids == [[123]]
    assert page.item() == 7
    assert tail_complete == fenced
    assert not other_complete
    # Extending the opt-in fence reuses the event; default output stays async.
    assert output.compute_completion_event is runner.early_event
