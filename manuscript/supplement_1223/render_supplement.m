function render_supplement(root)
% Rebuild the original six figures and, when supplied, the peak-error study.
if nargin==0
    root=fileparts(fileparts(mfilename('fullpath')));
end
q=load(fullfile(root,'data','derived','supplement.mat'));
dest=fullfile(root,'figures');
if ~exist(dest,'dir'), mkdir(dest); end
blue=[0 .255 .51]; red=[.75 .24 .08]; teal=[.015 .49 .42];
colors=[blue;red;teal;.42 .28 .61;.35 .36 .39];
mk={'o','s','^','d','v'};
f=canvas(7.05,2.95);
for k=1:2
    ax=panel(f,k,2);
    if k==1, a=q.S1_E_U; y='$E_U$'; else, a=q.S1_E_0; y='$E_0$'; end
    set(ax,'YScale','log');
    h=plot(ax,q.snr,a,'Color',[.72 .75 .79],'LineWidth',.68);
    p=plot(ax,q.snr,mean(a,2),'-o','Color',blue,'LineWidth',1.25,'MarkerSize',3.3,'MarkerIndices',1:2:29);
    b=plot(ax,q.snr,a(:,q.seeds==97),'-s','Color',red,'LineWidth',1,'MarkerSize',3,'MarkerIndices',2:2:29);
    xlim(ax,[-30 20]); xticks(ax,-30:10:20);
    if k==1, ylim(ax,[.01 1]); else, ylim(ax,[1e-7 1]); yticks(ax,10.^(-6:2:0)); end
    ylabel(ax,y,'Interpreter','latex'); xlabel(ax,'SNR (dB)');
    key(ax,[h(1),p,b],{'Individual runs','Mean','Seed 97'},'northwest');
    letter(f,ax,k,.01);
end
publish(f,dest,'S1');

f=canvas(7.05,2.95);
for k=1:2
    ax=panel(f,k,2);
    if k==1
        a=q.S2_mean; ylabel(ax,'Mean intersection over union'); ylim(ax,[0 1.05]);
    else
        a=q.S2_median_delay; ylabel(ax,'Median offset (samples)');
        set(ax,'YScale','log'); ylim(ax,[.1 100]); yticks(ax,10.^(-1:2));
    end
    for i=1:3
        p(i)=plot(ax,1:3,a(:,i),['-' mk{i}],'Color',colors(i,:),'LineWidth',1.15,'MarkerSize',4.3,'MarkerFaceColor','w');
    end
    xlim(ax,[.72 3.28]); xticks(ax,1:3); xticklabels(ax,{'<0','0 to 20','>20'}); xlabel(ax,'Pulse JNR (dB)');
    if k==1, key(ax,p,{'ISDRJ','ISRRJ','ISCRJ'},'southeast'); end
    letter(f,ax,k,.01);
end
publish(f,dest,'S2');

f=canvas(7.05,5.65);
fields={'S3_E_U','S3_D_S','S3_sjrif_db'};
ticks={'0','10','20','30','35'};
scale=[15 30 7];
for k=1:3
    bottom=.763-(k-1)*.326;
    ax=axes(f,'Position',[.10 bottom .767 .205]);
    a=q.(fields{k});
    ramp=interp1([-1 -.3 0 .3 1],[.62 .19 .07;.92 .62 .41;1 1 1;.51 .73 .86;.02 .21 .43],linspace(-1,1,257));
    style(ax); grid(ax,'off');
    for m=1:5
        for n=1:29
            face=ramp(129+round(128*a(m,n)/scale(k)),:);
            patch(ax,n+[-.5 .5 .5 -.5],m+[-.5 -.5 .5 .5],face,'EdgeColor',[.86 .88 .90],'LineWidth',.24);
        end
    end
    axis(ax,[.5 29.5 .5 5.5]);
    set(ax,'YTick',1:5,'YTickLabel',ticks,'TickLength',[.003 .003],'Layer','top');
    loc=find(ismember(q.snr,[-30 -26 -22 -18 -15 -12 -8 -5 -2 2 5 8 12 16 20]));
    xticks(ax,loc); xticklabels(ax,cellstr(num2str(q.snr(loc)')));
    ylabel(ax,'JSR (dB)'); xlabel(ax,'SNR (dB)');
    cb=axes(f,'Position',[.887 bottom .015 .205]); hold(cb,'on');
    for m=1:129
        face=ramp(2*m-1,:);
        patch(cb,[0 1 1 0],m+[-1 -1 0 0],face,'EdgeColor',face,'LineWidth',.20);
    end
    axis(cb,[0 1 0 129]); box(cb,'on');
    set(cb,'YaxisLocation','right','YTick',[0 64.5 129],'YTickLabel',num2str([-scale(k);0;scale(k)]),...
        'XTick',[],'FontName','Times New Roman','FontSize',8,'LineWidth',.5,'Layer','top');
    ylabel(cb,'dB');
    letter(f,ax,k,bottom-.105);
end
publish(f,dest,'S3');

f=canvas(7.05,3.24);
for k=1:2
    ax=panel(f,k,2);
    if k==1
        ax.Position=[.087 .223 .392 .739];
        names={'ReCoVP-Hybrid','MREDNet','PlainUNet','CVED-Net','CV-FISTA (8)'};
        for i=1:5
            a=q.(sprintf('S4_roc%d',i)); a=a(a(:,1)<=10.01,:);
            p(i)=plot(ax,a(:,1),a(:,2),'Color',colors(i,:),'LineWidth',1.05);
        end
        xlabel(ax,'Frame false-alarm probability (%)'); ylabel(ax,'Detection probability (%)');
        xlim(ax,[0 10]); ylim(ax,[0 101]); xticks(ax,0:2:10); key(ax,p,names,'southeast');
    else
        ax.Position=[.590 .223 .391 .739];
        names{5}='CV-Attn-UNet';
        set(ax,'YScale','log');
        for i=1:5
            a=q.(sprintf('S4_local%d',i));
            p(i)=plot(ax,a(:,1),a(:,2),['-' mk{i}],'Color',colors(i,:),'LineWidth',1.05,'MarkerSize',3.5);
        end
        xlabel(ax,'SNR (dB)'); ylabel(ax,'$E_{\Omega}$','Interpreter','latex');
        xlim(ax,[-30 20]); xticks(ax,-30:10:20); ylim(ax,[1e-6 2]); yticks(ax,10.^(-6:2:0));
        key(ax,p,names,'southeast');
    end
    letter(f,ax,k,.012);
end
publish(f,dest,'S4');

f=canvas(7.05,4.83);
models={'hybrid','plain_unet','mred_receiver'};
for row=1:2
    for col=1:3
        pos=[.092+(col-1)*.31 .618-(row-1)*.486 .267 .35];
        ax=axes(f,'Position',pos); style(ax); set(ax,'YScale','log');
        if row==1
            field='gain_error'; ylim(ax,[1e-5 1]); yticks(ax,10.^(-5:0));
            if col==1, ylabel(ax,'$|g-1|^2$','Interpreter','latex'); end
        else
            field='E_0'; ylim(ax,[1e-7 2]); yticks(ax,10.^(-6:2:0));
            if col==1, ylabel(ax,'$E_0$','Interpreter','latex'); end
        end
        a=q.(['S5_' models{col} '_' field]);
        for i=[1 2 3]
            ids=1+mod(i,3):4:29;
            p(i)=plot(ax,q.snr,a(:,i),['-' mk{i}],'Color',colors(4-i,:),'LineWidth',1.02,'MarkerSize',3.2,'MarkerIndices',ids);
        end
        if col>1, ax.YTickLabel={}; end
        if row==1 && col==1, key(ax,p(1:3),{'Clean','Independent','Shared'},'southwest'); end
        xlim(ax,[-30 20]); xticks(ax,-30:10:20); xlabel(ax,'SNR (dB)');
        letter(f,ax,(row-1)*3+col,pos(2)-.115);
    end
end
publish(f,dest,'S5');

f=canvas(7.05,4.92);
for row=1:2
    for col=1:3
        pos=[.088+(col-1)*.312 .615-(row-1)*.488 .268 .352];
        ax=axes(f,'Position',pos); style(ax);
        if row==1
            a=q.(sprintf('S6_pd%d',10*col)); ylim(ax,[0 1.045]); yticks(ax,0:.2:1);
            if col==1, ylabel(ax,'$P_D$','Interpreter','latex'); end
        else
            a=q.(sprintf('S6_EU%d',10*col)); set(ax,'YScale','log'); ylim(ax,[.01 1]);
            if col==1, ylabel(ax,'$E_U$','Interpreter','latex'); end
        end
        for i=1:5
            p(i)=plot(ax,q.S6_snr,a(:,i),['-' mk{i}],'Color',colors(i,:),'LineWidth',1.0,'MarkerSize',3.3);
        end
        if col>1, ax.YTickLabel={}; end
        if row==1 && col==1
            key(ax,p,{'0.10 \mus','0.30 \mus','0.60 \mus','0.90 \mus','1.20 \mus'},'southeast');
        end
        xlim(ax,[-20 0]); xticks(ax,-20:4:0); xlabel(ax,'SNR (dB)');
        letter(f,ax,(row-1)*3+col,pos(2)-.114);
    end
end
if isfile(fullfile(root,'data','review','peak_tail.csv'))
    publish(f,dest,'S7');
    render_peak_errors(root,dest);
else
    publish(f,dest,'S6');
end
end

function f=canvas(w,h)
f=figure('Units','inches','Position',[.1 .1 w h],'Visible','off','Color','w','Renderer','painters');
set(f,'PaperUnits','inches','PaperSize',[w h],'PaperPosition',[0 0 w h],'InvertHardcopy','off');
end
function ax=panel(f,k,n)
ax=axes(f,'Position',[.096+(k-1)/n .244 .383 .715]); style(ax);
end
function style(ax)
hold(ax,'on'); box(ax,'on'); grid(ax,'on');
set(ax,'FontName','Times New Roman','FontSize',8.7,'LineWidth',.65,'TickDir','in',...
    'TickLength',[.014 .014],'GridColor',[.84 .86 .89],'GridAlpha',1,'MinorGridAlpha',0,...
    'XMinorGrid','off','YMinorGrid','off','LabelFontSizeMultiplier',1.12);
end
function key(ax,p,names,place)
lg=legend(ax,p,names,'FontName','Times New Roman','FontSize',7.7,'Location',place,...
    'Color','w','Box','on','EdgeColor',[.15 .15 .15],'LineWidth',.5);
lg.ItemTokenSize=[14 8];
end
function letter(f,ax,k,low)
v=ax.Position;
annotation(f,'textbox',[v(1) low v(3) .053],'String',['(' char(96+k) ')'],...
    'HorizontalAlignment','center','VerticalAlignment','middle','EdgeColor','none',...
    'FontName','Times New Roman','FontSize',10,'Margin',0);
end
function publish(f,dest,name)
drawnow;
print(f,fullfile(dest,[name '.pdf']),'-dpdf','-painters');
print(f,fullfile(dest,[name '.png']),'-dpng','-r600');
close(f);
end
