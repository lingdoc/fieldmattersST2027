from glossing import evaluate_glosses


def evaluate_gloss_list(pred_gloss, gold_gloss):
    '''Evaluate a list of glossed sentences (list of strings).'''

    eval_gloss = evaluate_glosses(
        predicted_glosses=pred_gloss,
        gold_glosses=gold_gloss,
        )

    score_dict = {
        'MER': eval_gloss['morphemes']['error_rate'],
        'Morpheme accuracy': eval_gloss['morphemes']['accuracy'],
        'Word accuracy': eval_gloss['words']['accuracy']
    }

    return score_dict

def evaluate_gloss_df(pred_df, gold_df):
    '''Evaluate a dataframe of glossed sentences (column name: glosses).'''
    pred_gloss_list = pred_df['glosses'].tolist()
    gold_gloss_list = gold_df['glosses'].tolist()

    return evaluate_gloss_list(pred_gloss_list, gold_gloss_list)
