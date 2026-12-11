from CIMS.utils.parameter import list as PARAM


def prev_stock_existed(model, node, year):
    for year in [y for y in model.years if y < year]:
        pq, src = model.get_param(PARAM.provided_quantities, node, year, return_source=True)
        if pq.sum_provided_by_total() > 0:
            return True
    return False


def provides_nothing(model, node, year) -> bool:
    """True when the node's quantities come from this iteration's stock allocation and total 0
    or less."""
    pq, src = model.get_param(PARAM.provided_quantities, node, year, return_source=True)
    return (pq is not None) and (src == 'calculation') and (pq.sum_provided_by_total() <= 0)


def reentry_shares(model, node, year, techs) -> dict:
    """New market shares of a node's technologies, normalized to sum to 1: the mix that new
    supply would use. Empty when no technology has a positive new share."""
    shares = {}
    for tech in techs:
        try:
            s = model.get_param(PARAM.market_share_new, node, year, tech=tech)
        except (KeyError, TypeError):
            s = None
        if isinstance(s, (int, float)) and s > 0:
            shares[tech] = s
    total = sum(shares.values())
    return {t: s / total for t, s in shares.items()} if total > 0 else {}


def previous_nonzero_lcc(model, node, year) -> float:
    """The node's financial LCC in the latest earlier model year where it was not 0 (0 if none)."""
    for y in sorted((y for y in model.years if int(y) < int(year)), key=int, reverse=True):
        try:
            v = model.get_param(PARAM.lcc_financial, node, y)
        except (KeyError, TypeError):
            v = None
        if isinstance(v, (int, float)) and v != 0:
            return v
    return 0