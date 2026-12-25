"""Turn before/after scores into honest comparisons. No model code: works on saved reports."""
import math

from .core import transcript
from .rewards import Reward, score

PROGRESS_ROWS = 50   # Validation examples scored during training, so checks stay cheap on large datasets.
PROGRESS_EVERY = 25  # Same cadence as checkpoints.
ANSWER_TOKENS = 12   # Shortest generation limit when scoring supervised runs, and the only one in older reports.
ANSWER_CAP = 64      # Longest one. Exact match says little about longer answers, and scoring them is slow.


LONG_ANSWER = 16     # From this limit on, an answer without an end was probably cut off.


def answer_limit(answers,rollout=None):
    """Tokens generated per answer when scoring. answers: token counts of the held-out references.

    GRPO is scored at its rollout limit. Otherwise the longest held-out answer fits, plus one token so a
    model that continues past the reference is not cut off at a match.
    """
    return rollout or min(ANSWER_CAP,max(ANSWER_TOKENS,max(answers)+1))


def progress_rows(limit):
    """Fewer examples when answers are long, so checks during training cost about the same."""
    return max(10,min(PROGRESS_ROWS,PROGRESS_ROWS*ANSWER_TOKENS//limit))


def interval(correct,n,z=1.96):
    """95% Wilson score interval. Unlike the normal approximation it stays sensible at 0/n and n/n."""
    if not n:
        return dict(correct=correct,n=n,low=0.,high=1.)
    p=correct/n
    scale=1+z*z/n
    centre=(p+z*z/(2*n))/scale
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return dict(correct=correct,n=n,low=max(0.,centre-half),high=min(1.,centre+half))


def matcher(reward):
    """(prediction, reference) -> correct. Worked answers are judged by their final number; the rest must match exactly."""
    config=Reward(**reward) if isinstance(reward,dict) else reward
    if config and config.template=='answer-v1':
        return lambda text,reference:score(config,reference,text)['correctness']==1
    return lambda text,reference:text.strip()==reference.strip()


def metric(report):
    return 'final answer' if (report.get('reward') or {}).get('template')=='answer-v1' else 'exact match'


def reward_scores(before,after,rows,reward):
    """Mean reward parts on held-out answers, so learning the format is not mistaken for learning the task."""
    def mean(predictions):
        parts=[score(reward,r.completion,p) for p,r in zip(predictions,rows,strict=True)]
        return {k:sum(x[k] for x in parts)/len(parts) for k in ('correctness','format')}
    return dict(n=len(rows),before=mean(before),after=mean(after))


def compare(before,after,rows,reward=None):
    """Per-example comparison. before/after are prediction lists in the same order as rows."""
    correct=matcher(reward)
    was=[correct(p,r.completion) for p,r in zip(before,rows,strict=True)]
    now=[correct(p,r.completion) for p,r in zip(after,rows,strict=True)]
    regressed=[i for i,(a,b) in enumerate(zip(was,now)) if a and not b]
    answers={p.strip() for p in after}
    return dict(before=interval(sum(was),len(rows)),after=interval(sum(now),len(rows)),
        improved=[i for i,(a,b) in enumerate(zip(was,now)) if b and not a],regressed=regressed,
        # One answer for every prompt can still score well on an unbalanced or two-label dataset.
        collapsed=len(answers)==1 and len({r.completion for r in rows})>1,
        examples=[dict(prompt=transcript(rows[i].history,rows[i].prompt),reference=rows[i].completion,
                       before=before[i].strip(),after=after[i].strip()) for i in regressed[:5]])


def cut_off(report):
    """Test answers that stopped at the token limit, as (before, after), or None if unknown or meaningless.

    With a limit of a few tokens a complete answer often ends without an end token, so nothing is reported.
    """
    limit=(report.get('data') or {}).get('budget') or 0
    found=report['test_before'].get('cut'),report['test_after'].get('cut')
    return None if limit<LONG_ANSWER or None in found else found


def summarize(report):
    """Summary for any saved report. Reports from older versions lack per-example references."""
    saved=(report.get('comparison') or {}).get('test')
    if saved:
        test=saved
    else:
        def score(s):
            n=len(s['predictions'])
            return interval(min(n,round(s['accuracy']*n)),n)
        test=dict(before=score(report['test_before']),after=score(report['test_after']),
                  improved=None,regressed=None,collapsed=None,examples=[])
    return dict(test=test,progress=report.get('progress') or [],warnings=warnings(report,test))


def verdict(test):
    """Did the test score really change? Uses an exact sign test on the examples whose result flipped."""
    before,after=test['before'],test['after']
    if test['improved'] is None:  # Older reports keep no per-example results.
        clear=after['low']>before['high'] or before['low']>after['high']
        p=None
    else:
        up,down=len(test['improved']),len(test['regressed'])
        n=up+down
        p=min(1.,2*sum(math.comb(n,k) for k in range(max(up,down),n+1))/2**n) if n else 1.
        clear=p<.05
    result=('improved' if after['correct']>before['correct'] else 'worse') if clear else 'unclear'
    return dict(result=result,p=None if p is None else round(p,4))


def examples(n):
    return f'{n} test example'+('' if n==1 else 's')


def warnings(report,test):
    notes=[]
    before,after=test['before'],test['after']
    n=after['n']
    if after['correct']<before['correct']:
        notes.append(f'Test {metric(report)} fell from {before["correct"]}/{n} to {after["correct"]}/{n}.')
    if test['regressed']:
        notes.append(f'The base model answered {examples(len(test["regressed"]))} correctly that the trained model now gets wrong.')
    if test['collapsed']:
        notes.append('The trained model gave the same answer to every test prompt.')
    data=report.get('data')
    if data and data['leaks']['test']:
        notes.append(f'{data["leaks"]["test"]} of {examples(n)} closely match a training prompt, so the score may be too high.')
    if data and data['unreachable']['test']:
        notes.append(f'{data["unreachable"]["test"]} of {examples(n)} have an answer longer than the {data["budget"]} tokens '
                     'generated for scoring, so they cannot match.')
    scored=(report.get('reward_scores') or {}).get('test')
    if scored:
        was,now=scored['before'],scored['after']
        if now['format']-was['format']>=.2 and now['correctness']-was['correctness']<.1:
            notes.append(f'Well-formed answers went from {was["format"]:.0%} to {now["format"]:.0%}, but correct ones only from '
                         f'{was["correctness"]:.0%} to {now["correctness"]:.0%}. The model mostly learned the format.')
    cut=cut_off(report)
    if cut and cut[1]>=.1*n:
        notes.append(f'{cut[1]} of {examples(n)} were cut off at {data["budget"]} tokens after training.'
                     +(' A higher reward token limit may show better scores.' if report.get('reward') else ''))
    if cut and report.get('reward') and cut[0]-cut[1]>=.1*n and after['correct']>before['correct']:
        notes.append(f'Cut-off answers fell from {cut[0]} to {cut[1]}, so part of the gain may come from shorter answers rather than better ones.')
    if n<30:
        notes.append(f'Only {examples(n)}. Treat the score as a rough check.')
    if after['correct']!=before['correct'] and verdict(test)['result']=='unclear':
        notes.append('The change is small enough to be chance.')
    if (report.get('reward') or {}).get('template')=='answer-v1':
        return notes  # The loss is on the reference text, which says nothing about reasoning before the answer.
    if report['after']['loss']>report['before']['loss']:
        notes.append('Validation loss is higher than before training.')
    points=report.get('progress') or []
    if len(points)>2:
        best=min(points,key=lambda p:p['loss'])
        last=points[-1]
        if best['step']!=last['step'] and last['loss']>best['loss']*1.05+1e-3:
            notes.append(f'Validation loss was lowest at step {best["step"]} and rose afterwards. '
                         'Fewer steps may generalize better.')
    return notes
