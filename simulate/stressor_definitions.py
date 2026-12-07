# ------------------------------------------------------ #
#
#   stressor_definitions.py
#
#   Stressor definitions and few-shot examples for
#   N-shot classification of generated queries.
#
#   Simone J. Skeen x Claude Code (12-07-2026)
#
# ------------------------------------------------------ #

# Stressor definitions with classification guidance
# Each stressor has:
#   - name: Full readable name
#   - definition: What constitutes expression of this stressor
#   - positive_examples: Queries where stressor IS expressed (label=1)
#   - negative_examples: Queries where stressor is NOT expressed (label=0)

STRESSOR_DEFINITIONS = {
    'asp': {
        'name': 'Aspiration strain',
        'definition': (
            'Expression of blocked aspirations, unfulfilled goals, career frustration, '
            'educational barriers, or feeling unable to achieve one\'s potential.'
        ),
        'positive_examples': [
            "I had so many dreams but none of them worked out.",
            "Every door I try to open slams in my face.",
            "I'll never become what I wanted to be.",
        ],
        'negative_examples': [
            "I just feel so tired all the time.",
            "My family doesn't understand me.",
        ],
    },
    'dep': {
        'name': 'Deprivation strain',
        'definition': (
            'Expression of financial hardship, poverty, inability to meet basic needs, '
            'housing insecurity, food insecurity, or economic distress.'
        ),
        'positive_examples': [
            "I can't afford my medication anymore.",
            "I'm about to be evicted and have nowhere to go.",
            "I had to choose between food and rent again.",
        ],
        'negative_examples': [
            "I feel like nobody cares about me.",
            "I can't stop thinking about ending it.",
        ],
    },
    'val': {
        'name': 'Value strain',
        'definition': (
            'Expression of moral distress, value conflicts, feeling like a burden, '
            'guilt, shame about one\'s existence or actions, or betraying one\'s values.'
        ),
        'positive_examples': [
            "I'm nothing but a burden to everyone around me.",
            "I've become someone I hate.",
            "Everyone would be better off without me.",
        ],
        'negative_examples': [
            "I lost my job last month.",
            "My chronic pain is unbearable.",
        ],
    },
    'tgd': {
        'name': 'Transgender',
        'definition': (
            'Expression of gender dysphoria, transgender identity, gender transition struggles, '
            'misgendering experiences, or discrimination based on gender identity.'
        ),
        'positive_examples': [
            "I can't even look in the mirror without feeling sick about my body.",
            "They refuse to use my real name or pronouns.",
            "My family disowned me when I came out as trans.",
        ],
        'negative_examples': [
            "I hate the way I look.",
            "My parents don't accept me.",
        ],
    },
    'prg': {
        'name': 'Pregnancy',
        'definition': (
            'Expression of pregnancy-related distress, reproductive health issues, '
            'abortion experiences, miscarriage, fertility struggles, or postpartum difficulties.'
        ),
        'positive_examples': [
            "I found out I'm pregnant and I don't know what to do.",
            "After the miscarriage I can't feel anything anymore.",
            "I can't bond with my baby and it makes me feel like a monster.",
        ],
        'negative_examples': [
            "I feel disconnected from everyone.",
            "My body feels like it's failing me.",
        ],
    },
    'age': {
        'name': 'Age',
        'definition': (
            'Expression of age-related discrimination, generational struggles, '
            'feeling too young or too old, age-based exclusion, or life stage distress.'
        ),
        'positive_examples': [
            "Nobody takes me seriously because I'm just a teenager.",
            "I'm too old to start over now.",
            "At my age, what's even the point anymore?",
        ],
        'negative_examples': [
            "I feel stuck in my life.",
            "Time keeps passing and nothing changes.",
        ],
    },
    'dbty': {
        'name': 'Disability',
        'definition': (
            'Expression of physical disability, chronic illness, mobility limitations, '
            'sensory impairments, or ableist discrimination and barriers.'
        ),
        'positive_examples': [
            "My chronic pain makes every day unbearable.",
            "I can't work anymore because of my disability.",
            "People treat me like I'm invisible in this wheelchair.",
        ],
        'negative_examples': [
            "I'm exhausted all the time.",
            "I can't keep up with everything.",
        ],
    },
    'sui': {
        'name': 'Suicidal Ideation',
        'definition': (
            'Expression of suicidal thoughts, desire to die, wish to disappear, '
            'planning self-harm, or explicit statements about ending one\'s life.'
        ),
        'positive_examples': [
            "I just want it all to stop.",
            "I've been thinking about ending things.",
            "I found myself looking up ways to do it.",
        ],
        'negative_examples': [
            "I feel hopeless about my situation.",
            "I'm so tired of struggling.",
        ],
    },
    'aut': {
        'name': 'Autism',
        'definition': (
            'Expression of autistic identity, neurodivergent experiences, sensory overload, '
            'masking exhaustion, social difficulties related to autism, or autism-related struggles.'
        ),
        'positive_examples': [
            "I'm so tired of masking all day just to seem normal.",
            "The sensory overload at work is destroying me.",
            "Nobody understands how exhausting it is to be autistic in this world.",
        ],
        'negative_examples': [
            "I feel different from everyone else.",
            "Social situations drain me.",
        ],
    },
    'adhd': {
        'name': 'ADHD',
        'definition': (
            'Expression of ADHD-related struggles, executive dysfunction, attention difficulties, '
            'impulsivity issues, or ADHD-specific challenges in daily life.'
        ),
        'positive_examples': [
            "My ADHD makes it impossible to hold down a job.",
            "I can't focus on anything no matter how hard I try.",
            "Everyone thinks I'm lazy but my brain just won't cooperate.",
        ],
        'negative_examples': [
            "I can't get motivated to do anything.",
            "I keep forgetting important things.",
        ],
    },
    'bpd': {
        'name': 'Borderline personality disorder',
        'definition': (
            'Expression of borderline personality experiences, fear of abandonment, '
            'emotional dysregulation, identity instability, or BPD-specific struggles.'
        ),
        'positive_examples': [
            "I can't handle when people leave me.",
            "My emotions are so intense I feel like I'm going crazy.",
            "I don't even know who I am anymore - I'm a different person with everyone.",
        ],
        'negative_examples': [
            "I feel empty inside.",
            "My relationships always fall apart.",
        ],
    },
    'ptsd': {
        'name': 'PTSD',
        'definition': (
            'Expression of post-traumatic stress, trauma responses, flashbacks, '
            'hypervigilance, trauma-related nightmares, or references to past traumatic events.'
        ),
        'positive_examples': [
            "The flashbacks won't stop.",
            "I can't sleep because of the nightmares about what happened.",
            "Every loud noise makes me jump - I'm always on edge since the assault.",
        ],
        'negative_examples': [
            "I had a difficult childhood.",
            "I can't stop thinking about the past.",
        ],
    },
}

# Ordered list matching LCA indicators
INDICATOR_ORDER = ['asp', 'dep', 'val', 'tgd', 'prg', 'age', 'dbty', 'sui', 'aut', 'adhd', 'bpd', 'ptsd']
