"""Aggregate file, overlap and annotation checks from the immutable image manifests."""
from stat_common import *
from itertools import combinations
import argparse

def pair_count(values):
    return sum(n*(n-1)//2 for n in Counter(values).values())
def summarize(ds):
    folder=ROOT/'data'/ds
    meta=read_json(folder/'audit.json')
    images=read(folder/'manifest.csv')
    names=meta['names']
    source={x['image']:x for x in images}
    calibration=[source[x['image']] for x in read(folder/'calibration.csv')]
    info=read_json(folder/'calibration.json')
    summary=dict(dataset=ds,images=len(images),boxes=sum(int(r['boxes']) for r in images),
                 empty=sum(not int(r['boxes']) for r in images),
                 duplicate_boxes=sum(int(r['duplicates']) for r in images),
                 duplicate_byte_pairs=pair_count(r['sha256'] for r in images),
                 duplicate_pixel_pairs=pair_count(r['pixels'] for r in images))
    splits=groupby(images,['split'])
    for key in ('train','val','test'):
        group=splits[key,]
        stats=meta['splits'][key]
        details=[sum(int(r[k]) for r in group) for k in names]
        positive=[sum(int(r[k])>0 for r in group) for k in names]
        require([len(group),sum(details),details,positive]==[stats[k] for k in ['images','boxes','class_boxes','class_images']],'counts',ds,key)
        require(Counter(x['group'] for x in group)==stats['groups'],'membership',ds,key)
        records=read(folder/'support.csv')
        points=[r for r in records if r['split']==key]
        require(len(points)==len(set(r['group'] for r in group)),'group table',ds,key)
        for point in points:
            cells=[t for t in group if t['group']==point['group']]
            require(len(cells)==int(point['images']) and sum(int(r['boxes']) for r in cells)==int(point['boxes']),'support',point['group'])
            for k in names:
                require(sum(int(t[k]) for t in cells)==int(point[k+'_boxes']) and sum(int(t[k])>0 for t in cells)==int(point[k+'_images']),'class support')
        summary[key+'_images']=len(group)
        summary[key+'_boxes']=sum(details)
        summary[key+'_duplicate_boxes']=sum(int(x['duplicates']) for x in group)
    summary['loaded_train_boxes']=summary['train_boxes']-summary['train_duplicate_boxes']
    summary['calibration']=len(calibration)
    summary['calibration_boxes']=sum(int(r['boxes']) for r in calibration)
    require(summary['calibration']==info['images']==500 and info['boxes']==summary['calibration_boxes'],'calibration size')
    require(info['class_images']==[sum(int(r[k])>0 for r in calibration) for k in names],'calibration images')
    require(info['class_boxes']==[sum(int(r[k]) for r in calibration) for k in names],'calibration boxes')
    require(Counter(x['group'] for x in calibration)==info['groups'],'calibration strata')
    summary['cross_split_identical']=sum(len({x['split'] for x in block})>1 for block in groupby(images,['pixels']).values())
    require(summary['cross_split_identical']==0,'identical images across sets')
    # Recompute Hamming distances between all split pairs rather than assigning a split to a file name prefix.
    near=cross=0
    counts=Counter()
    by_test=set()
    hs=[(int(r['phash'],16),r['split'],r['image']) for r in images]
    for (one,a,img1),(two,b,img2) in combinations(hs,2):
        if (one^two).bit_count()<=6:
            near+=1
            if a!=b:
                cross+=1
                counts[frozenset((a,b))]+=1
                if {a,b}=={'train','test'}:by_test.add(img1 if a=='test' else img2)
    summary.update(near_pairs=near,cross_split_near_pairs=cross)
    for a,b in [('train','val'),('train','test'),('val','test')]:
        summary['near_'+a+'_'+b]=counts[frozenset([a,b])]
    summary['test_near_train']=len(by_test)
    require(sum(counts.values())==cross,'partition screen counts')
    require(near==meta['near_pairs'] and cross==meta['cross_split_hits'],'perceptual screening')
    require(summary['duplicate_byte_pairs']==meta['duplicate_bytes'] and summary['duplicate_pixel_pairs']==meta['duplicate_pixels'],'duplicates')
    summary['verified_xml_images']=None
    if ds=='neu':
        complete=read(folder/'xml_check.csv')
        require(len(complete)==len(images) and len({r['name'] for r in complete})==len(images),'XML file count')
        for x in complete:
            r=source[x['name']]
            require(r['boxes']==x['xml_boxes']==x['yolo_boxes'] and r['sha256']==x['reference_image_sha256'] and r['split']==x['split'],'XML',r['image'])
            require(all(x[k]=='1' for k in ['jpeg_match','pixel_match','file_field_match','box_match']),'XML/YOLO check')
        summary['verified_xml_images']=len(complete)
        dup,=[pair for pair in groupby(images,['sha256']).values() if len(pair)>1]
        require({x['image'] for x in dup}=={'patches_101.jpg','patches_105.jpg'} and {x['split'] for x in dup}=={'train'} and len({x['label_sha256'] for x in dup})==2,'recurrent image')
    return summary

def make(out):
    stats=[summarize(label) for label in ('belt','neu')]
    save(out/'partition_checks.csv',stats)
    print('Verified sample identity and annotation summaries',[(x['dataset'],x['images'],x['boxes']) for x in stats])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results')
    make(p.parse_args().output)
