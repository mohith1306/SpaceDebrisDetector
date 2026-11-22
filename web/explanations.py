"""Explain observable prediction/filter decisions, not hidden model reasoning."""

def explain(predictions, threshold, objects):
    debris = [p for p in predictions if p['class'] == 'debris']
    cutoff = f'{threshold:.0%}'
    if debris:
        strongest = max(p['confidence'] for p in debris)
        reason = (f"Debris selected: the model assigned the debris class to {len(debris)} "
                  f"object(s) above the {cutoff} threshold. Highest debris confidence: {strongest:.1%}.")
    elif predictions:
        best = max(predictions, key=lambda p:p['confidence'])
        reason = (f"No debris selected: the retained predictions use other classes. "
                  f"The strongest is {best['class'].replace('_', ' ')} at {best['confidence']:.1%}.")
        if objects == 'debris':
            reason += ' These boxes are hidden in Debris only mode; choose All space objects to see them.'
        else:
            reason += ' All space objects mode displays those boxes.'
    else:
        reason = (f"No boxes selected: no object prediction survived confidence filtering at {cutoff} "
                  'and duplicate-box suppression. This does not establish that the image contains no debris. '
                  'A lower threshold may reveal weaker predictions, but may also add false detections.')
    return {'decision':reason,
            'limitation':'This explains the output rules, not which visual features caused the prediction. '
                         'Confidence is a model score, not proof of correctness. Unfamiliar images can be missed or misclassified.'}
