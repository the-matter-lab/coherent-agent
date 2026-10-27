"""Validate and compare complete ordered-float and fixed-point QuIP# runs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from scripts.validation.compare_ifairy_int8_run import summary
from scripts.validation.verify_cached_scalar_run import check_quantized


def compare(dense, fixed):
    assert fixed['fixed_inplace'] and not dense.get('fixed_inplace')
    for report in (dense,fixed):
        check_quantized(report, report['max_new_tokens'])
        for key in ('model','model_revision','quip_source_revision','prompt_pair','initial_ids',
                    'cache_mode','max_new_tokens','stop_reason'):
            assert report[key] == fixed[key], key
    calls = checked = 0
    for before,after in zip(dense['steps'],fixed['steps']):
        old={(row['operator'],row['call']):row for row in before['records']
             if row['kind']=='scalar_dot' and row['operator'].endswith('/E8P')}
        new=[row for row in after['records'] if row['kind']=='fixed_inplace_dot']
        assert len(old)==len(new)
        for row in new:
            matched=old.pop((row['operator'],row['call']))
            for key in ('tokens','rows','columns'):
                assert row[key]==matched[key]
            calls+=1
        assert not old
        checked+=after['integer_reference_checks']
    result={'model':fixed['model'],'tokens_per_branch':fixed['max_new_tokens'],
            'dense':summary(dense),'fixed_inplace':summary(fixed),
            'aligned_projection_calls':calls,'exact_integer_outputs_checked':checked,
            'max_legacy_projection_relative_l2':max(row['integer_legacy_max_projection_relative_l2'] for row in fixed['steps']),
            'legacy_projection_differing_bits':sum(row['integer_legacy_differing_bits'] for row in fixed['steps'])}
    result['token_comparison_to_dense']=[
        {'matching_positions':sum(a==b for a,b in zip(old,new)),'total_positions':len(new),
         'first_different_position':next((i+1 for i,(a,b) in enumerate(zip(old,new)) if a!=b),None)}
        for old,new in zip(dense['generated_ids'],fixed['generated_ids'])]
    result['reductions']={field:{'factor':result['dense'][field]/result['fixed_inplace'][field],
                                'percent':100*(1-result['fixed_inplace'][field]/result['dense'][field])}
                          for field in ('retained_bits','differing_bits')}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dense',type=Path)
    parser.add_argument('fixed',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    reports=[]
    for path in (args.dense,args.fixed):
        with gzip.open(path,'rt') as stream:
            reports.append(json.load(stream))
    result=compare(*reports)
    result['input_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.dense,args.fixed)}
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
