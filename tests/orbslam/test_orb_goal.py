import math

from orbslam_nav.goal import combine


def test_yaw_turned_back_per_view_and_best_inliers_chosen():
    # Every view sees the goal at (1, 2) facing 0.3 rad: view k's yaw is 90 degrees * k more.
    found = [((1.0, 2.0, 0.3 + k * math.pi / 2), 10 * (k + 1)) for k in range(4)]
    goal = combine(found)
    assert goal.k == 3 and goal.inliers == 40
    assert (goal.x, goal.y) == (1.0, 2.0)
    assert math.isclose(goal.yaw, 0.3)
    assert all(v.agrees for v in goal.views)


def test_a_view_elsewhere_does_not_agree_and_unplaced_views_are_kept():
    found = [
        ((1.0, 2.0, 0.0), 30),
        ((5.0, 5.0, math.pi / 2), 12),
        (None, 0),
        ((1.1, 2.0, -math.pi / 2), 20),
    ]
    goal = combine(found)
    assert goal.k == 0
    assert [v.agrees for v in goal.views] == [True, False, False, True]
    assert goal.views[2].pose is None


def test_no_view_placed():
    assert combine([(None, 0)] * 4) is None


def test_vote_takes_the_group_with_most_inliers_not_the_best_single_view():
    # View 1 alone has the most inliers; views 0 and 2 agree and have more together.
    found = [((1.0, 2.0, 0.0), 30), ((6.0, 6.0, math.pi / 2 + 1.0), 50), ((1.05, 2.0, math.pi), 30)]
    assert combine(found).k == 1
    goal = combine(found, vote=True)
    assert goal.group == (0, 2) and goal.k in (0, 2)
    assert (goal.x, goal.y) == (1.0, 2.0) or (goal.x, goal.y) == (1.05, 2.0)


def test_vote_without_two_agreeing_views_gives_none():
    found = [((1.0, 2.0, 0.0), 30), ((6.0, 6.0, 0.0), 50), ((3.0, 9.0, 0.0), 10)]
    assert combine(found, vote=True) is None
    assert combine(found).group == (1,)
