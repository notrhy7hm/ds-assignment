from avito_ranker.features.buyer import add_buyer_context, personalize
from avito_ranker.pipelines import v5

__all__ = ["prepare", "personalize"]


def prepare(part, extra=()):
    return add_buyer_context(v5.prepare(part, extra), part)
