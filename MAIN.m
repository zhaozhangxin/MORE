clear;clc;

SEED=1;
rng(SEED,'twister');
X1=rand(500,128);
X2=rand(500,128);
X3=rand(500,128);
T = randi([1, 100], 500, 1); 
Status=randi([0, 1], 500, 1);

%% Input
% Xi (i=1,2,3)             N*d_i      Data matrix of the i-th omic with d_i features
% T             N*1          The observed time (N is the number of training samples)
% Status      N*1           The censoring Status (1 for the uncensored sample while 0 for the censored sample, respectively))

% Parameter Settings
kappa1=1e-3;                   % The range is [1e-3,1e-2,1e-1,1,1e1,1e2,1e3]
kappa2=1e-3;                   % The range is [1e-3,1e-2,1e-1,1,1e1,1e2,1e3]
iota=1e-2;                         % The range is [1e-3,1e-2,1e-1,1,1e1,1e2,1e3]
kappa3=1;                        % The range is [1e-3,1e-2,1e-1,1,1e1,1e2,1e3]
kappa4=1e2;                    % The range is [1e-3,1e-2,1e-1,1,1e1,1e2,1e3]


% Parameters of Augumented Lagarange Multiplier
zeta_l=1e-4;              % Corresponding to ones(1,fuzrul_num)*L=ones(1,N)
zeta=1e-4;                % Corresponding to miu_i=ones(N,1)*ones(1,N)/N*X_i*P_i
rho=1.2;                   %The scale factor of augumented lagarange multiplier
zeta_max=1e6;         %The upper bound of augumented lagarange multiplier

modal_num=3;        % The number of omics (M)
psi=0.1;                    % The scaling parameter of group-wise correction strategy
iteration=10;            % The iterative times


m_i=15;                   %The dimension of omics-specific representations
m_c=10;                  %The dimension of omics-sharable representation
fuzrul_num=4;         % The number of fuzzy rules (J)
Y_num=50;              % The number of time points (Z)

addpath(genpath(pwd));


%% Procedure

X{1}=X1;
X{2}=X2;
X{3}=X3;

% Calculate the target matrix Y
Y_int=ceil(max(T))/Y_num;
Y_1=ceil(T./Y_int);
    
Y=zeros(size(Y_1,1),Y_num);   
for i00=1:size(Y,1)
    Y(i00,Y_1(i00))=1;
end
    

% Calculate the event indicator matrix Y
[sample_num,label_num]=size(Y);

Y_tilde=zeros(sample_num,label_num);
for i0=1:sample_num
    event_posi=find(Y(i0,:)==1);
    Y_tilde(i0,event_posi:end)=1;
end


% Random initialization
for i1=1:modal_num
    orid_num(i1)=size(X{i1},2);
    H_s{i1}=rand(sample_num,m_i);
    P{i1}=rand(orid_num(i1),m_i);
    lambda{i1}=rand(sample_num,m_i);
    miu{i1}=ones(sample_num,1)*(1/sample_num).*ones(1,sample_num)*X{i1}*P{i1};
    sigma(i1)=norm(H_s{i1}-miu{i1},'fro');
end

zeta=repmat(zeta,modal_num,1);
mathcal_L=m_i*(modal_num+1);
L=rand(fuzrul_num,sample_num);
L_0=L;
V=rand(m_i,m_i);
F=rand(m_i,m_c);
W=rand(label_num+1,label_num);
lambda_L=rand(fuzrul_num,fuzrul_num);
H = calculate_H(H_s,V);
eps1=1e-10;

for i2=1:fuzrul_num
    sigma_h(i2,:)=rand(1,mathcal_L);
    Q{i2}=rand(mathcal_L+1,label_num);
    w{i2}=rand(label_num+1,label_num);
    lambda_h{i2}=rand(sample_num,mathcal_L);
    U{i2}=rand(mathcal_L,mathcal_L);
    miu_h{i2}=repmat(rand(1,mathcal_L),sample_num,1);
    miu_h_matrix(i2,:)=mean(miu_h{i2});
end


%% Iterative update
for iter=1:iteration
    
    fprintf('iteration %d\n', iter)
    R_v{iter}=V;
    M=miu_h_matrix;    
    membship= cal_menbership(H,miu_h_matrix,sigma_h);

    % calculate the belief mass b_{j,k} and predictive uncertainty u_{j,k}
    for a0=1:sample_num
        for a1=1:fuzrul_num
            G0=membship(a0,a1).*[1,H(a0,:)];
            G{a0}(a1,:)=G0;
            fuz_out=G0*Q{a1};
            b_0(a1,:)=[fuz_out,label_num];
            s(a0,a1)=sum(b_0(a1,:));
        end
         b{a0}=b_0./s(a0,:)';
    end
    
    % calculate the joint mass b{k}
    B=calculate_B(b);
    
    % calculate the prediction of event  r_{j,k} (fuzzy rules)
    for a0=1:sample_num
        for a1=1:fuzrul_num
            r0{a0}(a1,:)=b{a0}(a1,:)*w{a1};
            r{a0}(a1,:)=flip(sequence_bottomup(flip(r0{a0}(a1,:)),label_num))';
        end
    end
     
    % calculate the prediction of event rate r_{k} (integration)
    for a0=1:sample_num
        R0(a0,:)=B(a0,:)*W;
        R(a0,:)=flip(sequence_bottomup(flip(R0),label_num))';
    end
    
    
    % step1 -- updata H_i^s
    for i1=1:modal_num
        delta_Hs_1=kappa1/(sigma(i1))^2*(H_s{i1}-miu{i1});
        
        delta_Hs_2_1=zeros(sample_num,m_i);
        for i3=1:m_i
            for i4=1:fuzrul_num
                    delta_Hs_2_1=delta_Hs_2_1+(H_s{i1}*U{i4}((i1*m_i+1):((i1+1)*m_i),i1*m_i+i3)-miu_h{i4}(:,i1*m_i+i3))*(iota/(2*(sigma_h(i4,i1*m_i+i3)+eps1).^2))...
                        *U{i4}((i1*m_i+1):((i1+1)*m_i),i1*m_i+i3)';
            end
        end          
        delta_Hs_2_2=-iota/2*(L'*M(:,(i1*m_i+1):((i1+1)*m_i)));
        delta_Hs_2=iota/2*delta_Hs_2_1+delta_Hs_2_2;
        
        delta_Hs_3=zeros(sample_num,m_i);
        for i6=1:sample_num
            delta_Hs_3_1=zeros(1,m_i);
            for i7=1:fuzrul_num
                for i8=1:label_num
                    if i8==1 && Status(i6)==1
                    delta_Hs_3_nume=membship(i6,i7)*(w{i7}(1:label_num,i8))'*Q{i7}((2+i1*m_i):((i1+1)*m_i+1),:)'./s(i6,i7);
                    delta_Hs_3_deno=b{i6}(i7,:)*w{i7}(:,i8)+eps1;
                    delta_Hs_3_11=Y_tilde(i6,i8)*delta_Hs_3_nume/delta_Hs_3_deno;
                    delta_Hs_3_1=delta_Hs_3_1+delta_Hs_3_11;
                    elseif Status(i6)==1
                    delta_Hs_3_nume=membship(i6,i7)*(w{i7}(1:label_num,i8)-w{i7}(1:label_num,i8-1))'*Q{i7}((2+i1*m_i):((i1+1)*m_i+1),:)'./s(i6,i7);
                    delta_Hs_3_deno=b{i6}(i7,:)*(w{i7}(:,i8)-w{i7}(:,i8-1))+eps1;    
                    delta_Hs_3_11=Y_tilde(i6,i8)*delta_Hs_3_nume/delta_Hs_3_deno;
                    delta_Hs_3_1=delta_Hs_3_1+delta_Hs_3_11;
                    end
                end
            end
            if Status(i6)==1
                delta_Hs_3(i6,:)=-kappa3/2*delta_Hs_3_1;
            end
        end
         
        for i9=1:sample_num
            delta_Hs_4_1=zeros(1,m_i);
            for i10=1:fuzrul_num
                if Status(i9)==0
                    delta_Hs_4_11=membship(i9,i10)*(ones(1,label_num)-Y_tilde(i9,:))*w{i10}(1:label_num,:)'*Q{i10}((2+i1*m_i):((i1+1)*m_i+1),:)'./s(i9,i10);
                    delta_Hs_4_1=delta_Hs_4_1+delta_Hs_4_11;
                else
                    delta_Hs_4_11=membship(i9,i10)*(ones(1,label_num)-Y_tilde(i9,:))*w{i10}(1:label_num,:)'*Q{i10}((2+i1*m_i):((i1+1)*m_i+1),:)'./s(i9,i10);
                    delta_Hs_4_12=membship(i9,i10)*(Y_tilde(i9,:))*w{i10}(1:label_num,:)'*Q{i10}((2+i1*m_i):((i1+1)*m_i+1),:)'./s(i9,i10);
                    delta_Hs_4_1=delta_Hs_4_1+(delta_Hs_4_11-delta_Hs_4_12);
                end
            end             
            delta_Hs_4(i9,:)=kappa4/2*delta_Hs_4_1;
        end
        
       delta_H_s{i1}=delta_Hs_1+delta_Hs_2+delta_Hs_3+delta_Hs_4;
    end
    
    
    %  step2 -- updata P_i
    for i1=1:modal_num            
            P_new{i1}=pinv(zeta(i1)*X{i1}'*ones(sample_num,1)/sample_num*ones(1,sample_num)*X{i1})*(X{i1}'*ones(sample_num,1)/...
            sample_num*ones(1,sample_num)*lambda{i1}+zeta(i1)*X{i1}'*ones(sample_num,1)/sample_num*ones(1,sample_num)*miu{i1});             
    end
    
    
    %  step3 -- update miu_i
    for i1=1:modal_num
        miu_new{i1}=(sigma(i1)^2)/(sigma(i1)^2*zeta(i1)+kappa1)*(zeta(i1)*ones(sample_num,1)/sample_num*ones(1,sample_num)*X{i1}*P{i1}...
            -lambda{i1}+kappa1/(sigma(i1)^2)*H_s{i1});
    end
    
    
    %  step4 -- update V
    sum_H_s=zeros(sample_num,m_i);
    for i1=1:modal_num
        sum_H_s=sum_H_s+H_s{i1};
    end
        delta_V=kappa2*sum_H_s'*(sum_H_s*V*F-sum_H_s*F)*F';
        
        
    %  step5 -- update F
   V_star=optimal_V(R_v,sum_H_s,F);
   delta_F=kappa2*(V_star'*sum_H_s'-sum_H_s')*(sum_H_s*V_star*F-sum_H_s*F);

   
    %  step6 -- update sigma_i
    for i1=1:modal_num
        sigma_new(i1)=norm(H_s{i1}-miu{i1},'fro');
    end

    
    % step7 -- update U_j
    for i2=1:fuzrul_num
          U_new{i2}=pinv(H'*H)*(H'*miu_h{i2});
    end
  
    
   % step8  -- update miu_h
    for i2=1:fuzrul_num
          miu_h_new{i2}=ones(sample_num,1)/sample_num*ones(1,sample_num)*H*U{i2};
    end
    
    for i2=1:fuzrul_num
        miu_h_matrix(i2,:)=mean(miu_h_new{i2});
    end
    
    corr_num1=0;
    corr_num2=0;
    correction1=zeros(1,mathcal_L);
    correction2=zeros(1,mathcal_L);
    for i2=1:fuzrul_num
        for i14=1:sample_num
            if L(i2,i14)==1
                correction1=correction1+H(i14,:);
                corr_num1=corr_num1+1;
            else
                correction2=correction2+H(i14,:);          
                corr_num2=corr_num2+1;
            end
        end    
        if corr_num1==0
            miu_h_matrix(i2,:)=miu_h_matrix(i2,:)-psi*(correction2/corr_num2-miu_h_matrix(i2,:));
        elseif corr_num2==0.
            miu_h_matrix(i2,:)=miu_h_matrix(i2,:)+psi*(correction1/corr_num1-miu_h_matrix(i2,:));
        else
        miu_h_matrix(i2,:)=miu_h_matrix(i2,:)+psi*(correction1/corr_num1-miu_h_matrix(i2,:));
        miu_h_matrix(i2,:)=miu_h_matrix(i2,:)-psi*(correction2/corr_num2-miu_h_matrix(i2,:));
        end
    end

     
   % step9 -- update L
   delta_L=-iota/2*M*H'+2*lambda_L*L_0+2*zeta_l*(L_0*L_0'-eye(fuzrul_num))*L_0;
   L_new0=L_0-delta_L;
   L_new=L_new0;
   [~,fc_index]=max(L_new);
   for i13=1:sample_num
       fuzrul_mark=1:fuzrul_num;
       L_new(fc_index(i13),i13)=1;
       L_new(fuzrul_mark~=fc_index(i13),i13)=0;
   end
   
   
   % step10 -- update sigma_H
   for i2=1:fuzrul_num
       for i12=1:mathcal_L
           sigma_h_new(i2,i12)=norm(H*U{i2}(:,i12)-miu_h{i2}(:,i12),2);
       end
   end
  
   
   % step11 -- update W_j
   for i2=1:fuzrul_num
        for i8=1:label_num
            delta_w{i2}(:,i8)=zeros(label_num+1,1);
            if i8==1
               for i14=1:sample_num
                   delta_w_10=Y(i14,i8)*b{i14}(i2,:)'/(b{i14}(i2,:)*w{i2}(:,i8)+eps1)-Y(i14,i8+1)*b{i14}(i2,:)'/(b{i14}(i2,:)*w{i2}(:,i8+1)-b{i14}(i2,:)*w{i2}(:,i8)+eps1); 
                   delta_w_11=b{i14}(i2,:)*w{i2}(:,i8)*(1-Y_tilde(i14,i8))*b{i14}(i2,:)';
                   if Status(i14)==1
                       delta_w_12=b{i14}(i2,:)*w{i2}(:,i8)*Y_tilde(i14,i8)*b{i14}(i2,:)';
                       delta_w{i2}(:,i8)= delta_w{i2}(:,i8)-kappa3/2*delta_w_10+kappa4/2*(delta_w_11+delta_w_12);
                   else
                       delta_w{i2}(:,i8)= delta_w{i2}(:,i8)+kappa4/2*delta_w_11;
                   end
               end
            elseif i8==label_num
                for i14=1:sample_num
                   delta_w_10=Y(i14,i8)*b{i14}(i2,:)'/(b{i14}(i2,:)*(w{i2}(:,i8)-w{i2}(:,i8-1))+eps1);    
                   delta_w_11=b{i14}(i2,:)*w{i2}(:,i8)*(1-Y_tilde(i14,i8))*b{i14}(i2,:)';
                  if Status(i14)==1
                       delta_w_12=b{i14}(i2,:)*w{i2}(:,i8)*Y_tilde(i14,i8)*b{i14}(i2,:)';
                       delta_w{i2}(:,i8)= delta_w{i2}(:,i8)-kappa3/2*delta_w_10+kappa4/2*(delta_w_11+delta_w_12);
                   else
                       delta_w{i2}(:,i8)= delta_w{i2}(:,i8)+kappa4/2*delta_w_11;
                  end
                end
            else
                for i14=1:sample_num
                   delta_w_10=Y(i14,i8)*b{i14}(i2,:)'/(b{i14}(i2,:)*(w{i2}(:,i8)-w{i2}(:,i8-1))+eps1)-Y(i14,i8+1)*b{i14}(i2,:)'/(b{i14}(i2,:)*(w{i2}(:,i8+1)-w{i2}(:,i8))+eps1);    
                   delta_w_11=b{i14}(i2,:)*w{i2}(:,i8)*(1-Y_tilde(i14,i8))*b{i14}(i2,:)';
                  if Status(i14)==1
                       delta_w_12=b{i14}(i2,:)*w{i2}(:,i8)*Y_tilde(i14,i8)*b{i14}(i2,:)';
                       delta_w{i2}(:,i8)= delta_w{i2}(:,i8)-kappa3/2*delta_w_10+kappa4/2*(delta_w_11+delta_w_12);
                   else
                       delta_w{i2}(:,i8)= delta_w{i2}(:,i8)+kappa4/2*delta_w_11;
                  end
                end
            end
        end
   end

   
   % step12 --  update W
    for i8=1:label_num
        delta_W(:,i8)=zeros(label_num+1,1);
        if i8==1
           for i14=1:sample_num
               delta_W_10=Y(i14,i8)*B(i14,:)'/(B(i14,:)*W(:,i8)+eps1)-Y(i14,i8+1)*B(i14,:)'/(B(i14,:)*(W(:,i8+1)-W(:,i8))+eps1); 
               delta_W_11=B(i14,:)*W(:,i8)*(1-Y_tilde(i14,i8))*B(i14,:)';
               if Status(i14)==1
                   delta_W_12=B(i14,:)*W(:,i8)*Y_tilde(i14,i8)*B(i14,:)';
                   delta_W(:,i8)= delta_W(:,i8)-kappa3/2*delta_W_10+kappa4/2*(delta_W_11+delta_W_12);
               else
                   delta_W(:,i8)= delta_W(:,i8)+kappa4/2*delta_W_11;
               end
           end
        elseif i8==label_num
            for i14=1:sample_num
               delta_W_10=Y(i14,i8)*B(i14,:)'/(B(i14,:)*(W(:,i8)-W(:,i8-1))+eps1);    
               delta_W_11=B(i14,:)*W(:,i8)*(1-Y_tilde(i14,i8))*B(i14,:)';
              if Status(i14)==1
                   delta_W_12=B(i14,:)*W(:,i8)*Y_tilde(i14,i8)*B(i14,:)';
                   delta_W(:,i8)= delta_W(:,i8)-kappa3/2*delta_W_10+kappa4/2*(delta_W_11+delta_W_12);
               else
                   delta_W(:,i8)= delta_W(:,i8)+kappa4/2*delta_W_11;
              end
            end
        else
            for i14=1:sample_num
               delta_W_10=Y(i14,i8)*B(i14,:)'/(B(i14,:)*(W(:,i8)-W(:,i8-1))+eps1)-Y(i14,i8+1)*B(i14,:)'/(B(i14,:)*(W(:,i8+1)-W(:,i8))+eps1);    
               delta_W_11=B(i14,:)*W(:,i8)*(1-Y_tilde(i14,i8))*B(i14,:)';
              if Status(i14)==1
                   delta_W_12=B(i14,:)*W(:,i8)*Y_tilde(i14,i8)*B(i14,:)';
                   delta_W(:,i8)= delta_W(:,i8)-kappa3/2*delta_W_10+kappa4/2*(delta_W_11+delta_W_12);
               else
                   delta_W(:,i8)= delta_W(:,i8)+kappa4/2*delta_W_11;
              end
            end
        end
    end

    
   % step13 -- update Q_j
    for i2=1:fuzrul_num
        delta_Q_1=zeros(mathcal_L+1,label_num);
        delta_Q_2=zeros(mathcal_L+1,label_num);
        delta_Q_3=zeros(mathcal_L+1,label_num);
        for i14=1:sample_num 
            for i8=1:label_num
                if i8==1 && Status(i14)==1
                    delta_Q_10=G{i14}(i2,:)'*Y(i14,i8)*w{i2}(1:end-1,i8)'/([G{i14}(i2,:)*Q{i2},label_num]*w{i2}(:,i8)+eps1);
                elseif Status(i14)==1
                    delta_Q_10=G{i14}(i2,:)'*Y(i14,i8)*(w{i2}(1:end-1,i8)-w{i2}(1:end-1,i8-1))'/([G{i14}(i2,:)*Q{i2},label_num]*(w{i2}(:,i8)-w{i2}(:,i8-1))+eps1);
                else
                    delta_Q_10=zeros(mathcal_L+1,label_num);
                end
                delta_Q_1=delta_Q_1+delta_Q_10;
                delta_Q_20=1/s(i14,i2)*G{i14}(i2,:)'*(1-Y_tilde(i14,i8))*w{i2}(1:end-1,i8)';
                delta_Q_2=delta_Q_2+delta_Q_20;
                if Status(i14)==1
                    delta_Q_30=1/s(i14,i2)*G{i14}(i2,:)'*(Y_tilde(i14,i8))*w{i2}(1:end-1,i8)';
                    delta_Q_3=delta_Q_3+delta_Q_30;
                end
            end
        end
        delta_Q{i2}=-kappa3/2*delta_Q_1+kappa4/2*(delta_Q_2-delta_Q_3);
    end
    
    
    % update all variables in this iteration
    for i1=1:modal_num
        H_s{i1}=H_s{i1}-delta_H_s{i1};
        H_s{i1}=mapminmax(H_s{i1}',0,1)';
        P{i1}=P_new{i1};
        P{i1}=mapminmax(P{i1}',0,1)';
        miu{i1}=miu_new{i1};
        miu{i1}=mapminmax(miu{i1},0,1);
        sigma(i1)=sigma_new(i1);
        lambda{i1}=zeta(i1)*(miu{i1}-ones(sample_num,1)/sample_num*ones(1,sample_num)*X{i1}*P{i1})+lambda{i1};
        zeta(i1)=min(rho*zeta(i1),zeta_max);
    end
   
    for i2=1:fuzrul_num
        U{i2}=U_new{i2};
        U{i2}=mapminmax(U{i2},0,1);
        miu_h{i2}=repmat(miu_h_matrix(i2,:),sample_num,1);
        w{i2}=w{i2}-delta_w{i2};
        w{i2}=mapminmax(w{i2},0,1);
        Q{i2}=Q{i2}-delta_Q{i2};
        Q{i2}=mapminmax(Q{i2},0,1);
    end
    
     V=V+delta_V;
     V=mapminmax(V,0,1);
     F=F-delta_F;
     F=mapminmax(F,0,1);
     L_0=L_new0;
     L=L_new;
     sigma_h=sigma_h_new;
     W=W-delta_W;
     W=mapminmax(W,0,1);
     H = calculate_H(H_s,V);
    
     lambda_L=zeta_l*(L*L'-eye(fuzrul_num))+ lambda_L;
     lambda_L=mapminmax(lambda_L',0,1)';
     zeta_l=min(rho*zeta_l,zeta_max);
                              
end


%% Function of calculating the complete representation matrix
function H = calculate_H(H_s,V)
    modal_num=size(H_s,2);
    [sample_num,m_i]=size(H_s{1});
    H_s_sum=zeros(sample_num,m_i);
    H_=cell2mat(H_s);
    for i1=1:modal_num
        H_s_sum=H_s_sum+H_s{i1};
    end
    H_c=H_s_sum*V;
    H=[H_c H_];
end


%% Function of calculating the normalized firing strength
function membship= cal_menbership(H,miu_h_matrix,sigma_h)
frule_num=size(sigma_h,1);
[fsample_num,fd]=size(H);
for i=1:frule_num
    fcentroid=miu_h_matrix(i,:);
    fvariance=sigma_h(i,:)+eps;
    for j=1:fsample_num
        for k=1:fd
            fmean=fcentroid(k);
            fsigma=fvariance(k);
            membship_matrix(j,k)=exp(-(H(j,k)-fmean)^2/(2*fsigma^2))+eps;
        end
    end
    membship_00=cumprod(membship_matrix,2);
    membship_01=membship_00(:,fd);
    membship_1(:,i)=membship_01;
end
membship_2=sum(membship_1,2);
membship=membship_1./membship_2;
end


%% Function of calculating the joint mass (Fuse the masses between different fuzzy rules with Dempster-Shafer theory (DST))
function B=calculate_B(b)
sample_num=size(b,2);
[fuzrul_num,orilabel_num_p1]=size(b{1});
for i1=1:sample_num
    for i3=1:(fuzrul_num-1)
          if i3==1
            C0=b{i1}(i3,1:end-1)'*b{i1}(i3+1,1:end-1);
            C=sum(sum(C0-diag(diag(C0))));
                for i2=1:orilabel_num_p1
                    if i2<orilabel_num_p1
                        B(i1,i2)=1/(1-C)*(b{i1}(i3,i2)*b{i1}(i3+1,i2)+b{i1}(i3,i2)*b{i1}(i3+1,orilabel_num_p1)+b{i1}(i3+1,i2)*b{i1}(i3,orilabel_num_p1));
                    else
                        B(i1,i2)=1/(1-C)*b{i1}(i3+1,orilabel_num_p1)*b{i1}(i3,orilabel_num_p1);
                    end
                end
            else
                C0=B(i1,1:end-1)'*b{i1}(i3+1,1:end-1);
                C=sum(sum(C0-diag(diag(C0))));
                for i2=1:orilabel_num_p1
                    if i2<orilabel_num_p1
                        B(i1,i2)=1/(1-C)*(B(i1,i2)*b{i1}(i3+1,i2)+B(i1,i2)*b{i1}(i3+1,orilabel_num_p1)+b{i1}(i3+1,i2)*B(i1,orilabel_num_p1));
                    else
                        B(i1,i2)=1/(1-C)*b{i1}(i3+1,orilabel_num_p1)*B(i1,orilabel_num_p1);
                    end
                end
         end
    end
end
                 
end


%% Function of calculating the V* (Theorem 1)
function V_star = optimal_V(R_v,sum_H_s,F)
pre_iter=size(R_v,2);
for i=1:pre_iter
    max_value(i)=norm(sum_H_s*R_v{i}*F-sum_H_s*F,'fro');
end
[~,V_star]=max(max_value);
end

