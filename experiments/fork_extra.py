from .fork import configure,settings,segment,source,path

if __name__=='__main__':
    for seed in settings['seeds']:
        configure(seed)
        segment(seed,'late',800,900,path(seed,'keyB',800),'fair')
        segment(seed,'key_only',0,800,source(seed),'key_only')
