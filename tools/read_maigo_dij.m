function [Dij,meta,columns,smk] = read_maigo_dij(folder,rowOrder)
% Read a completed, column-streamed MAIGO matrix, in Gy per incident primary.
% rowOrder='xyz' (default): x fastest; reshape a column to [nx ny nz].
% rowOrder='matrad': permute to [ny nx nz], after verifying physical CT axes.
% Request a fourth output for sparse smk.Ad, smk.AdStar and smk.An
% (Gy^2 per incident primary). It is [] for dose-only matrices.
% Save with: save('dij.mat','Dij','meta','columns','-v7.3').
if nargin<2, rowOrder='xyz'; end
assert(any(strcmp(rowOrder,{'xyz','matrad'})),'Unknown row order');
assert(isfile(fullfile(folder,'COMPLETE')),'Dij run is incomplete');
meta=jsondecode(fileread(fullfile(folder,'grid.json')));
columns=readtable(fullfile(folder,'columns.csv'));
n=prod(meta.shape_xyz); m=meta.columns;
assert(height(columns)==m && isequal(columns.column(:),(0:m-1)'),'Column index mismatch');
Dij=spalloc(n,m,sum(columns.nnz));
smk=[];
loadSMK=nargout>=4 && isfield(meta,'smk');
if loadSMK
    assert(strcmp(meta.smk.layout,'float32_triplets_in_dose_row_order') && ...
        isequal(meta.smk.fields(:),{'Ad';'AdStar';'An'}),'Unknown SMK layout');
    smk=struct();
    for k=1:3
        smk.(meta.smk.fields{k})=spalloc(n,m,sum(columns.nnz));
    end
end
for j=1:m
    path=fullfile(folder,sprintf('column_%06d',j-1),'dose.bin');
    f=fopen(path,'r','ieee-le'); assert(f>=0,'Cannot open column');
    closeFile=onCleanup(@()fclose(f));
    assert(strcmp(char(fread(f,8,'*char')'),'MDIJCOL1'),'Invalid column format');
    h=fread(f,3,'uint64=>double');
    info=dir(path);
    assert(numel(h)==3 && h(1)==n && h(2)==meta.histories_per_column && h(3)==columns.nnz(j) && info.bytes==32+8*h(3),'Column size/header mismatch');
    idx=fread(f,h(3),'uint32=>double',4);
    if h(3)>0
        assert(fseek(f,36,'bof')==0,'Cannot seek column');
        val=fread(f,h(3),'single=>double',4);
    else
        val=zeros(0,1);
    end
    assert(numel(val)==h(3) && all(idx<n) && all(diff(idx)>0) && all(isfinite(val)&val>0),'Invalid sparse column');
    if strcmp(rowOrder,'matrad')
        nx=meta.shape_xyz(1); ny=meta.shape_xyz(2);
        ix=mod(idx,nx); iy=mod(floor(idx/nx),ny); iz=floor(idx/(nx*ny));
        idx=iy+ny*(ix+nx*iz);
    end
    Dij(:,j)=sparse(idx+1,ones(size(idx)),val,n,1);
    clear closeFile
    if loadSMK
        path=fullfile(folder,sprintf('column_%06d',j-1),'smk.bin');
        info=dir(path);
        assert(isscalar(info) && info.bytes==12*h(3),'Missing or invalid SMK column');
        if h(3)==0, continue; end
        f=fopen(path,'r','ieee-le'); assert(f>=0,'Cannot open SMK column');
        closeFile=onCleanup(@()fclose(f));
        values=fread(f,[3 h(3)],'single=>double');
        clear closeFile
        assert(numel(values)==3*h(3) && all(isfinite(values(:)) & values(:)>=0),'Invalid SMK values');
        for k=1:3
            smk.(meta.smk.fields{k})(:,j)=sparse(idx+1,ones(size(idx)),values(k,:)',n,1);
        end
    end
end
meta.loaded_row_order=rowOrder;
end
