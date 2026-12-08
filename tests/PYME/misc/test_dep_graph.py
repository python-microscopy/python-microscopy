import numpy as np

from PYME.misc.depGraph import arrangeNodes


def test_shared_recipe_consumer_of_producers_at_different_layers():
    earlier_producer, later_producer, consumer = object(), object(), object()
    graph = {
        earlier_producer: set(),
        "earlier": {earlier_producer},
        later_producer: {"source"},
        "later": {later_producer},
        consumer: {"earlier", "later"},
    }

    positions, _ = arrangeNodes(graph)

    assert positions.keys() == set(graph) | {"source"}
    assert all(np.isfinite(point).all() for point in positions.values())
    assert positions[earlier_producer][0] + 1 == positions[later_producer][0]
    assert positions[later_producer][0] < positions["later"][0] < positions[consumer][0]
