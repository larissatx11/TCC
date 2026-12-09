# Arteria · CAD Retinografia

Sistema de apoio à análise bilateral de retinografias desenvolvido no TCC.
Funciona em CPU ou em uma GPU NVIDIA com CUDA. A execução local não exige
o dataset completo nem o download de pesos. O sistema não substitui o exame
diagnóstico e ainda não foi validado para uso clínico.

## Rodar com Docker Compose (recomendado neste projeto)

Na raiz do repositório, inicie somente o CAD em CPU:

```powershell
docker compose up --build cad
```

Para usar a GPU NVIDIA, escolha esta variante **no lugar** da anterior:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.cad-gpu.yaml up --build cad
```

As duas variantes usam a mesma porta: abra <http://127.0.0.1:8501> na
máquina onde o Docker está rodando. Para encerrar, pressione `Ctrl+C`
no terminal dessa execução. O serviço é opcional; `docker compose up`
sem nome de serviço continua iniciando só o Jupyter. Iniciar o CAD sozinho
não inicia nem recria o Jupyter.

O build gera `apps/cad/weights/arteria_inicial.pt` dentro da imagem e
verifica a inferência em CPU com um par simulado. Não usa dados de
pacientes nem baixa pesos de modelos.

A variante GPU precisa do mesmo suporte NVIDIA do contêiner de treinamento
e usa PyTorch com CUDA 12.8. Ela coloca na GPU o modelo e os tensores
das duas imagens e dos dados demográficos; o pré-processamento continua
na CPU. Se o CUDA não estiver disponível, o CAD informa o erro, sem mudar
silenciosamente para CPU. Para comparar versões de dispositivo, feche
uma antes de iniciar a outra.

## Rodar sem Docker no Windows

Na raiz do repositório, com Python 3.11 ou 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
.\.venv\Scripts\python.exe -m pip install -e ".[cad]"
.\.venv\Scripts\python.exe -m cimt_experiment.cad_checkpoint --verify
.\.venv\Scripts\python.exe -m streamlit run apps/cad/app.py --server.address 127.0.0.1 --server.maxUploadSize 12
```

Abra <http://127.0.0.1:8501>. Para encerrar, pressione `Ctrl+C`.
Em Linux, use `.venv/bin/python` no lugar de `.\.venv\Scripts\python.exe`.
Se já tiver um ambiente do projeto com PyTorch e Torchvision, use o
Python dele e instale apenas o extra `.[cad]`. Se o checkpoint inicial
já existir, pule o comando que o cria.

## Organização

- `apps/cad/app.py`: formulário Streamlit, mensagens e visualização.
- `.streamlit/config.toml` e `apps/cad/theme.css`: paleta, tipografia e
  estilo da interface. As logos e a fonte Inter são servidas localmente.
- `src/cimt_experiment/cad_inference.py`: validação, preparo do caso,
  carregamento dos pesos e inferência sem dependência do Streamlit.
- `src/cimt_experiment/cad_checkpoint.py`: criação do checkpoint inicial.
- `src/cimt_experiment/cad_report.py`: exportação do relatório em PDF.
- `config.yaml`: fonte do pré-processamento e da escala de normalização
  da idade usada no treino. Essas transformações são reaproveitadas do
  pipeline existente.

## Nova análise e PDF

Envie um JPEG ou PNG bruto do OD e outro do OE do mesmo paciente,
preencha idade e gênero e clique em **Realizar análise**. O limite é
de 12 MiB e 16 megapixels por olho.

A idade deve ser não negativa. Os limites do treinamento não restringem
o formulário: servem apenas para normalizar a idade na escala do modelo.
Para idades fora da faixa de treinamento, o sistema informa que o
desempenho nessa faixa não foi verificado.

O aplicativo mostra as duas imagens usadas na análise, a indicação de
espessamento e a pontuação em porcentagem. A barra marca o ponto de corte
de 50% (0,5), inclusive quando a pontuação fica exatamente nele. O PDF
apresenta as mesmas informações e identifica o modelo.
Ele é montado em memória. O CAD não salva uploads, resultados ou
histórico.

O checkpoint inicial é da MobileNetV3-Small com pesos aleatórios fixos.
A tela e o PDF identificam esses resultados como produzidos com pesos
não treinados, sem validade clínica. A interface é a mesma quando você
usa um checkpoint treinado.

## Trocar pelos pesos finais

Aponte para um checkpoint confiável gerado por `train-final`. Os caminhos
relativos são resolvidos a partir da raiz do repositório:

```powershell
$env:CIMT_CAD_CHECKPOINT = "resultados/modelos/swin_t_full.pt"
docker compose up cad
```

Para a GPU, use o comando com os dois arquivos Compose mostrado acima.
Sem Docker, defina a mesma variável e rode o comando do Streamlit da
seção anterior. Em Linux, use `export CIMT_CAD_CHECKPOINT=...`.

Use o mesmo YAML do treinamento. Por padrão, o aplicativo usa
`config.yaml`; para usar outro arquivo, defina `CIMT_CAD_CONFIG`.
No Docker, tanto o checkpoint quanto um YAML alternativo devem estar
em `resultados/` (pasta montada somente para leitura).
O checkpoint é carregado em modo estrito. Um arquivo ausente ou
incompatível gera erro, sem voltar silenciosamente aos pesos iniciais.
O escore não é interpretado como probabilidade calibrada ou diagnóstico.
Para voltar ao checkpoint inicial, encerre o Streamlit e remova a variável
com `Remove-Item Env:CIMT_CAD_CHECKPOINT`.

## Preparar uma implantação privada

Use o perfil de implantação com um arquivo treinado do projeto:

```powershell
$env:CIMT_CAD_CHECKPOINT = "resultados/modelos/swin_t_full.pt"
docker compose -f docker-compose.yaml -f docker-compose.cad-deploy.yaml up --build cad
```

Para usar CUDA, inclua `-f docker-compose.cad-gpu.yaml` antes de `up`.
A configuração exige um caminho explícito e não abre o formulário se o
modelo estiver indisponível, incompatível ou marcado como não treinado.
Os detalhes de erros de configuração ficam nos logs do serviço.

O serviço continua acessível apenas na máquina que roda o Docker. Em um
servidor, coloque-o atrás de HTTPS e de controle de acesso antes de permitir
conexões externas. A opção de implantação não adiciona autenticação nem
valida o modelo para uso clínico. Use apenas imagens autorizadas. O sistema
não grava os dados do formulário nem mantém histórico.

## Testes

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_cad_*.py" -v
```
