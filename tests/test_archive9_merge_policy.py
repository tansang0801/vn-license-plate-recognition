"""Keep excluded-node bridges and held-out memberships out of added training."""
import unittest
from scripts.merge_vnlp_archive9 import classify

def sample(i,g,part='train',digest=None):
    return dict(image_id=i,group_id=g,partition=part,image_sha256=digest or i,family=g,source_image='train/images/'+i+'.png')
def nearest(i,g,val=30,test=30,train=30):
    return dict(image_id=i,group_id=g,min_validation=val,min_test=test,min_train=train)

class MergePolicyTests(unittest.TestCase):
    def test_excluded_node_blocks_distinct_frame_sibling_group(self):
        addons=[sample('different-frame','video'),sample('safe','other')]
        index=[nearest('different-frame','video'),nearest('excluded-node','video',test=12),nearest('safe','other')]
        decisions,risk=classify(addons,index,set(),set())
        self.assertEqual(risk,{'video'})
        self.assertEqual({r['image_id'] for r in decisions if r['status']=='added_train'},{'safe'})

    def test_queue_byte_match_and_validation_never_added(self):
        addons=[sample('pending','a'),sample('copy','b',digest='vnlp-byte'),sample('val','c','validation'),sample('kept','d')]
        index=[nearest(r['image_id'],r['group_id']) for r in addons]
        decisions,_=classify(addons,index,{'pending'},{'vnlp-byte'})
        self.assertEqual({r['image_id'] for r in decisions},{'pending','copy','kept'})
        self.assertEqual({r['image_id'] for r in decisions if r['status']=='added_train'},{'kept'})

    def test_review_boundary_and_train_similar_frames_are_distinct(self):
        addons=[sample('on-boundary','a'),sample('above-boundary','b'),sample('train-neighbor','c')]
        index=[nearest('on-boundary','a',val=12),nearest('above-boundary','b',val=13),nearest('train-neighbor','c',train=2)]
        decisions,_=classify(addons,index,set(),set())
        self.assertEqual({r['image_id'] for r in decisions if r['status']=='added_train'},{'above-boundary','train-neighbor'})

if __name__=='__main__':unittest.main()
