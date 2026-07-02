from swe_ssr_agent.repair_pilot import load_repair_pilot_config
from swe_ssr_agent.dataset import _load_feedbackeval
import traceback

cfg = load_repair_pilot_config('configs/feedbackeval_repair_pilot.yaml')
dc = cfg.to_dataset_config()
print('dataset.path:', dc.path)
try:
    list(_load_feedbackeval(dc))
    print('loaded')
except Exception as e:
    traceback.print_exc()
