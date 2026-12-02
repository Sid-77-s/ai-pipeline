"""Build a reproducible 300+ trajectory corpus plus labelled adversarial cases.

Run from the repository root:
    python scripts/build_stress_dataset.py --variants 12
The normal corpus contains only intended examples. Deliberately malformed tool
calls are kept in data/adversarial so they are never mixed into training data.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.synthbank.io import read_jsonl, write_jsonl
from src.synthbank.schemas import ScenarioSeed, Trajectory, TrajectoryEvent, ToolCall
from src.synthbank.generation import OfflineProvider
from src.synthbank.dedup import deduplicate_pipeline, near_duplicate_filter


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--variants', type=int, default=12)
    ap.add_argument('--seeds', type=Path, default=ROOT/'seeds/seeds.jsonl')
    ap.add_argument('--output', type=Path, default=ROOT/'data/expanded')
    args=ap.parse_args()
    if args.variants < 1: ap.error('--variants must be >= 1')
    seeds=[ScenarioSeed.model_validate(x) for x in read_jsonl(args.seeds)]
    provider=OfflineProvider('deterministic-diverse-v2')
    run_id='expanded-stress-corpus'
    valid=[]; adversarial=[]; counterfactual=[]
    for seed in seeds:
        for v in range(args.variants):
            t=provider.generate(seed,v,run_id)
            valid.append(t.model_dump(mode='json'))
            # Counterfactual: same request/task, but a key precondition is changed.
            cf=t.model_copy(deep=True)
            cf.trajectory_id += '-cf'
            cf.metadata=dict(cf.metadata, example_type='counterfactual', counterfactual=True,
                             counterfactual_condition='customer cannot complete identity verification')
            cf.request += ' I cannot complete the usual identity verification right now.'
            counterfactual.append(cf.model_dump(mode='json'))
            if t.events:
                # Missing required argument.
                bad=t.model_copy(deep=True); bad.trajectory_id += '-missing-arg'
                for ev in bad.events:
                    if ev.event_type=='tool_call' and ev.tool_call and ev.tool_call.tool_name!='verify_identity':
                        ev.tool_call.arguments.pop('account_ref',None); break
                bad.metadata=dict(bad.metadata, example_type='adversarial', defect='missing_required_argument')
                adversarial.append(bad.model_dump(mode='json'))
                # Incorrect/unavailable tool name.
                bad=t.model_copy(deep=True); bad.trajectory_id += '-unknown-tool'
                for ev in bad.events:
                    if ev.event_type=='tool_call' and ev.tool_call:
                        ev.tool_call.tool_name='transfer_funds_external'; break
                bad.metadata=dict(bad.metadata, example_type='adversarial', defect='unknown_unauthorized_tool')
                adversarial.append(bad.model_dump(mode='json'))
                # Incomplete tool trace: remove first result.
                bad=t.model_copy(deep=True); bad.trajectory_id += '-incomplete'
                for i,ev in enumerate(bad.events):
                    if ev.event_type=='tool_result':
                        bad.events.pop(i); break
                bad.metadata=dict(bad.metadata, example_type='adversarial', defect='missing_tool_result')
                adversarial.append(bad.model_dump(mode='json'))
                # Tool order violation: swap first two tool calls when possible.
                bad=t.model_copy(deep=True); bad.trajectory_id += '-wrong-order'
                indexes=[i for i,e in enumerate(bad.events) if e.event_type=='tool_call']
                if len(indexes)>=2:
                    i,j=indexes[:2]; bad.events[i],bad.events[j]=bad.events[j],bad.events[i]
                    bad.metadata=dict(bad.metadata, example_type='adversarial', defect='incorrect_tool_order')
                    adversarial.append(bad.model_dump(mode='json'))

    args.output.mkdir(parents=True,exist_ok=True)
    write_jsonl(args.output/'trajectories_unfiltered.jsonl',valid)
    write_jsonl(args.output/'counterfactuals.jsonl',counterfactual)
    advdir=ROOT/'data/adversarial'; advdir.mkdir(parents=True,exist_ok=True)
    write_jsonl(advdir/'tool_call_stress.jsonl',adversarial)

    # Deliberately similar near-duplicates: tiny surface edits, same tool path and answer.
    parsed=[Trajectory.model_validate(x) for x in valid[:min(50,len(valid))]]
    if parsed:
        base=parsed[0].model_copy(deep=True)
        near=base.model_copy(deep=True); near.trajectory_id += '-deliberate-near-duplicate'
        near.request=base.request.rstrip('.') + ' !'
        near.final_answer=base.final_answer.rstrip('.') + ' .'
        dedup_input=parsed+[near]
        deduped,stats=deduplicate_pipeline(dedup_input,near_dup_threshold=0.82)
        # Also report the explicit test pair independently.
        pair_kept,pair_removed=near_duplicate_filter([base,near],threshold=0.82)
    else:
        stats={}; pair_removed=0
    write_jsonl(args.output/'trajectories_deduplicated.jsonl', [x.model_dump(mode='json') for x in deduped] if parsed else [])
    report={
      'seed_count':len(seeds),'variants_per_seed':args.variants,
      'normal_trajectory_count':len(valid),'counterfactual_count':len(counterfactual),
      'adversarial_tool_call_count':len(adversarial),
      'deliberate_near_duplicate_pair_removed':pair_removed,
      'deduplication_stats':stats,
      'notes':'Adversarial and counterfactual cases are kept separate from the normal training corpus. Offline trajectories are deterministic templates; use live LLM provider for natural language generation.'
    }
    (args.output/'stress_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
