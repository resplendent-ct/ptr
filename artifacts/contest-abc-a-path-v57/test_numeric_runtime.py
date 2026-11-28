import json
import unittest
import numpy as np
import numeric_runtime as runtime


def reference(x, state, values, ordered):
    result = []
    for row in x:
        leaves = []
        for root in state['roots']:
            at = root
            while state['nodes'][at][1] >= 0:
                feature, left, right, threshold = state['nodes'][at]
                at = left if row[feature] <= threshold else right
            leaves.append(values[at])
        if ordered:
            value = state['intercept']
            for leaf in leaves:
                value += leaf
        else:
            value = state['intercept'] + np.asarray(leaves).sum()
        result.append(value)
    return np.asarray(result)


class NumericRuntimeTests(unittest.TestCase):
    def setUp(self):
        runtime.clear()
        # Unequal-depth trees, a root that is already a leaf, and cancellation.
        self.state = dict(roots=[0,5,6], intercept=1e16, nodes=[
            [0,1,2,0.], [0,-1,-1,0.], [1,3,4,.5],
            [0,-1,-1,0.], [0,-1,-1,0.], [0,-1,-1,0.],
            [0,7,8,-.2], [0,-1,-1,0.], [0,-1,-1,0.]])
        self.values = np.array([0.,-1e16,-5.,-1e16,-1e16,1.,0.,2.,3.])

    def test_scalar_chunk_boundaries_empty_and_split_equality(self):
        rng = np.random.default_rng(129)
        for count in (0,1,2,255,256,257,513):
            x = rng.normal(size=(count,2))
            if count:x[0]=[0.,.5]
            for ordered in (False,True):
                expected = reference(x,self.state,self.values,ordered)
                np.testing.assert_array_equal(runtime.predict_forest(x,self.state,self.values,ordered=ordered),expected)

    def test_live_leaf_updates_and_replaced_geometry(self):
        x = np.tile(np.array([[.4,.6],[-.5,1.]]),(130,1))
        runtime.predict_forest(x,self.state,self.values,ordered=True)
        self.values[4] = -1e16+8
        self.state['nodes'] = [row.copy() for row in self.state['nodes']]
        self.state['nodes'][0][3] = 1.
        np.testing.assert_array_equal(runtime.predict_forest(x,self.state,self.values,ordered=True),reference(x,self.state,self.values,True))

    def test_cache_does_not_mutate_serialized_metadata(self):
        before = json.dumps(self.state)
        runtime.predict_forest(np.zeros((2,2)),self.state,self.values,ordered=True)
        runtime.array(self.state['nodes'])
        self.assertEqual(before,json.dumps(self.state))
        with self.assertRaises(ValueError):runtime.array(self.state['nodes'])[0,0]=1

    def test_validation_clear_accepts_in_place_geometry_edits(self):
        x=np.array([[.4,.6]])
        runtime.predict_forest(x,self.state,self.values,ordered=True)
        self.state['nodes'][0][3]=1.
        # Model.validate invokes this before validating any numerical branch.
        runtime.clear()
        np.testing.assert_array_equal(runtime.predict_forest(x,self.state,self.values,ordered=True),reference(x,self.state,self.values,True))

    def test_fixed_reference_norms_preserve_kernel_and_live_arrays(self):
        import gas_experts
        rng=np.random.default_rng(5203);a=rng.normal(size=(31,16));b=rng.normal(size=(120,16));source=b.tolist()
        expected=gas_experts.kernel(a,b,.2)
        norms=runtime.squared_norms(source)
        self.assertIs(norms,runtime.squared_norms(source))
        np.testing.assert_array_equal(gas_experts.kernel(a,b,.2,reference_norms=norms),expected)
        b[0]*=2
        np.testing.assert_array_equal(runtime.squared_norms(b),(b*b).sum(1))
        source[0]=b[0].tolist();runtime.clear()
        np.testing.assert_array_equal(runtime.squared_norms(source),(b*b).sum(1))


if __name__ == '__main__':unittest.main()
