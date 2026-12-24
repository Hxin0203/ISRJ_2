function render_comparisons(root)
% MATLAB R2021a. Render only archived measurements in the revised comparison set.
q = load(fullfile(root,'复算与图源','data','derived','comparison_figures.mat'));
dest = fullfile(root,'figures');
if ~exist(dest,'dir'), mkdir(dest); end
names = {'ReCoVP-Hybrid','CVED-Net','GMM-OMP','Max-TF'};
colors = [.01 .33 .57; .46 .24 .63; .11 .49 .38; .37 .38 .40];
marks = {'o','^','d','v'};

f = canvas(7.08,2.80);
for k=1:2
    ax = panel(f,k);
    if k==1, field='SNR'; else, field='JSR'; end
    a = q.(['main_EU_' field]); x = q.(['main_EU_x_' field]);
    set(ax,'YScale','log');
    h = lineplot(ax,x,a,colors,marks);
    ylabel(ax,'$E_U$','Interpreter','latex');
    xlabel(ax,[field ' (dB)']);
    ylim(ax,[.007 10]); yticks(ax,10.^(-2:1));
    if k==1
        xlim(ax,[-31 21]); xticks(ax,-30:10:20);
    else
        xlim(ax,[-1 36]); xticks(ax,0:5:35);
        lg=key(ax,h,names,'northwest');
        lg.NumColumns=2;
        lg.FontSize=7.0;
    end
    letter(f,ax,k,.015);
end
publish(f,dest,'Fig6_waveform_error');

f = canvas(7.08,2.80);
for k=1:2
    ax = panel(f,k);
    if k==1, field='SNR'; else, field='JSR'; end
    a = 100*q.(['main_PD_' field]); x=q.(['main_PD_x_' field]);
    h = lineplot(ax,x,a,colors,marks);
    ylabel(ax,'$P_D$ (\%)','Interpreter','latex');
    xlabel(ax,[field ' (dB)']); ylim(ax,[0 104]); yticks(ax,0:20:100);
    if k==1
        xlim(ax,[-31 21]); xticks(ax,-30:10:20);
        key(ax,h,names,'southeast');
    else
        xlim(ax,[-1 36]); xticks(ax,0:5:35);
    end
    letter(f,ax,k,.015);
end
publish(f,dest,'Fig7_fixed_threshold_detection');

f = canvas(7.08,5.65);
fields = {'S3_E_U','S3_D_S','S3_sjrif_db'};
scales = [15 45 12];
ramp = interp1([-1 -.3 0 .3 1],...
    [.62 .19 .07;.92 .62 .41;1 1 1;.51 .73 .86;.02 .21 .43],linspace(-1,1,257));
for k=1:3
    bottom = .763-(k-1)*.326;
    ax=axes(f,'Position',[.10 bottom .767 .205]); style(ax); grid(ax,'off');
    a=q.(fields{k}); assert(all(abs(a(:))<=scales(k)));
    for m=1:5
        for n=1:29
            face=ramp(129+round(128*a(m,n)/scales(k)),:);
            patch(ax,n+[-.5 .5 .5 -.5],m+[-.5 -.5 .5 .5],face,...
                'EdgeColor',[.86 .88 .90],'LineWidth',.24);
        end
    end
    axis(ax,[.5 29.5 .5 5.5]);
    set(ax,'YTick',1:5,'YTickLabel',{'0','10','20','30','35'},...
        'TickLength',[.003 .003],'Layer','top');
    loc=find(ismember(q.snr,[-30 -26 -22 -18 -15 -12 -8 -5 -2 2 5 8 12 16 20]));
    xticks(ax,loc); xticklabels(ax,cellstr(num2str(q.snr(loc)')));
    xlabel(ax,'SNR (dB)'); ylabel(ax,'JSR (dB)');
    cb=axes(f,'Position',[.887 bottom .015 .205]); hold(cb,'on');
    for m=1:129
        face=ramp(2*m-1,:);
        patch(cb,[0 1 1 0],m+[-1 -1 0 0],face,'EdgeColor',face,'LineWidth',.20);
    end
    axis(cb,[0 1 0 129]); box(cb,'on');
    set(cb,'YaxisLocation','right','YTick',[0 64.5 129],...
        'YTickLabel',num2str([-scales(k);0;scales(k)]),'XTick',[],...
        'FontName','Times New Roman','FontSize',8,'LineWidth',.5,'Layer','top');
    ylabel(cb,'dB'); letter(f,ax,k,bottom-.105);
end
publish(f,dest,'S3');

f=canvas(7.08,3.12);
for k=1:2
    ax=panel(f,k);
    if k==1
        h=gobjects(4,1);
        for i=1:4
            a=q.(sprintf('S4_roc%d',i)); a=a(a(:,1)<=10.01,:);
            h(i)=plot(ax,a(:,1),a(:,2),'Color',colors(i,:),'LineWidth',1.1);
        end
        xlabel(ax,'Frame false-alarm probability (%)');
        ylabel(ax,'Detection probability (%)');
        xlim(ax,[0 10]); ylim(ax,[0 102]); xticks(ax,0:2:10);
        key(ax,h,names,'east');
    else
        set(ax,'YScale','log'); h=gobjects(3,1);
        indices=[1 2 4];
        for i=1:3
            a=q.(sprintf('S4_local%d',i)); c=indices(i);
            h(i)=plot(ax,a(:,1),a(:,2),['-' marks{c}],...
                'Color',colors(c,:),'LineWidth',1.1,'MarkerSize',3.2);
        end
        xlabel(ax,'SNR (dB)'); ylabel(ax,'$E_{\Omega}$','Interpreter','latex');
        xlim(ax,[-30 20]); xticks(ax,-30:10:20);
        ylim(ax,[1e-6 2]); yticks(ax,10.^(-6:2:0));
        key(ax,h,names(indices),'southeast');
    end
    letter(f,ax,k,.015);
end
publish(f,dest,'S4');

f=canvas(7.08,2.95);
referenceColors=[.46 .24 .63;.11 .49 .38;.01 .33 .57];
for k=1:2
    ax=panel(f,k); set(ax,'YScale','log');
    if k==1
        a=q.S5_gain_error;
        ylabel(ax,'$|g-1|^2$','Interpreter','latex');
        ylim(ax,[1e-5 1]); yticks(ax,10.^(-5:0));
    else
        a=q.S5_E_0;
        ylabel(ax,'$E_0$','Interpreter','latex');
        ylim(ax,[1e-7 2]); yticks(ax,10.^(-6:2:0));
    end
    h=lineplot(ax,q.S5_snr,a,referenceColors,{'^','s','o'});
    xlim(ax,[-30 20]); xticks(ax,-30:10:20); xlabel(ax,'SNR (dB)');
    if k==1, key(ax,h,{'Clean','Independent noise','Same noise'},'southwest'); end
    letter(f,ax,k,.015);
end
publish(f,dest,'S5');
fprintf('Rendered five revised figure pairs from four-method measurements.\n');
end

function f=canvas(w,h)
f=figure('Units','inches','Position',[.1 .1 w h],'Visible','off',...
    'Color','w','Renderer','painters');
set(f,'PaperUnits','inches','PaperSize',[w h],'PaperPosition',[0 0 w h],...
    'InvertHardcopy','off');
end

function ax=panel(f,k)
ax=axes(f,'Position',[.096+(k-1)*.496 .233 .382 .728]); style(ax);
end

function style(ax)
hold(ax,'on'); box(ax,'on'); grid(ax,'on');
set(ax,'FontName','Times New Roman','FontSize',8.6,'LineWidth',.65,...
    'TickDir','in','TickLength',[.014 .014],'GridColor',[.86 .87 .89],...
    'GridAlpha',1,'MinorGridAlpha',0,'XMinorGrid','off','YMinorGrid','off',...
    'LabelFontSizeMultiplier',1.08);
end

function h=lineplot(ax,x,a,colors,marks)
h=gobjects(size(a,2),1);
for i=1:size(a,2)
    assert(all(isfinite(a(:,i))));
    h(i)=plot(ax,x,a(:,i),['-' marks{i}],'Color',colors(i,:),...
        'LineWidth',1.1,'MarkerSize',3,'MarkerFaceColor',colors(i,:));
    if numel(x)>20, h(i).MarkerIndices=1:2:numel(x); end
end
end

function lg=key(ax,h,names,place)
lg=legend(ax,h,names,'FontName','Times New Roman','FontSize',7.7,...
    'Location',place,'Color','w','Box','on','EdgeColor',[.15 .15 .15],...
    'LineWidth',.5,'Interpreter','none');
lg.ItemTokenSize=[13 8];
end

function letter(f,ax,k,low)
v=ax.Position;
annotation(f,'textbox',[v(1) low v(3) .055],...
    'String',['(' char(96+k) ')'],'HorizontalAlignment','center',...
    'VerticalAlignment','middle','EdgeColor','none',...
    'FontName','Times New Roman','FontSize',10,'Margin',0);
end

function publish(f,dest,name)
drawnow;
print(f,fullfile(dest,[name '.pdf']),'-dpdf','-painters');
print(f,fullfile(dest,[name '.png']),'-dpng','-r600');
close(f);
end
