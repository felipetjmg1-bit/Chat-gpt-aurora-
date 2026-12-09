# Baseline de engenharia: Aurora Chat IA

> Documento de referência para manutenção. Status e capacidades abaixo descrevem apenas o escopo documentado no repositório; não representam certificação, validação independente ou prontidão de produção.

## Identificação e maturidade

- **Projeto:** Aurora Chat IA
- **Maturidade observada:** Aplicação conversacional funcional dependente de provedor externo
- **Organização responsável:** Impulso Digital Soluções em IA
- **Repositório:** https://github.com/felipetjmg1-bit/Chat-gpt-aurora-

## Escopo verificável

Interface Gradio em português integrada à API OpenAI, com histórico limitado. A trilha Speckle Automate é um componente separado e não integra o fluxo de chat.

## Arquitetura observável

Python; Gradio; API OpenAI; configuração por OPENAI_API_KEY e OPENAI_MODEL.

## Instalação e execução

Siga os comandos e pré-requisitos da seção correspondente no [README](../README.md). Não execute comandos presumidos: quando não houver instrução de instalação, registre essa lacuna antes de declarar o projeto reproduzível.

## Plano mínimo de validação

Instalação limpa; teste unitário; inicialização local Gradio; teste de ausência de chave; verificar que segredos não aparecem em logs ou commits.

## Segurança, privacidade e limites

Informar que prompts podem ser enviados ao provedor externo; nunca versionar chaves; definir retenção e aviso de privacidade.

## Critérios para declarar uma versão pronta

- [ ] Instalação reproduzível a partir de ambiente limpo.
- [ ] Testes automatizados executados e resultado registrado.
- [ ] Configuração e variáveis de ambiente documentadas, sem segredos versionados.
- [ ] Limitações, dependências externas e dados demonstrativos identificados.
- [ ] Release com changelog, versão e instruções de rollback.
- [ ] Evidências de execução anexadas sem expor dados pessoais ou credenciais.

## Política de atualização

Atualize este documento sempre que arquitetura, dependências, capacidades, limites ou maturidade mudarem. Diferencie claramente **planejado**, **implementado**, **testado** e **validado externamente**.
